#!/usr/bin/env python3
"""
Stop Hunt策略综合回测程序
支持多币种批量回测，生成训练集和测试集对比图表
"""

import pandas as pd
import numpy as np
import os
import warnings
from datetime import datetime
from typing import Dict, List, Tuple
import multiprocessing as mp
from functools import partial

# 导入本地模块
from strategy import run_strategy, calculate_returns
from utils import (
    parse_params_file, 
    generate_param_combinations,
    load_data,
    calculate_performance_metrics,
    format_param_string,
    split_train_test_data
)
from visualization import create_summary_visualization, print_results_summary
from config import (
    BASE_DIR, DATA_DIR, RESULTS_DIR, PARAMS_FILE,
    TEST_SET_START_DATE, SUPPORTED_CRYPTOS,
    WINDOW_COMBINATIONS, FIXED_PARAMS, DYNAMIC_PARAMS
)

warnings.filterwarnings('ignore')

def run_single_crypto_backtest(crypto: str, params: Dict, data_dir: str) -> Tuple[str, str, Tuple]:
    """
    运行单个币种的单个参数组合回测
    
    Args:
        crypto: 加密货币代码
        params: 策略参数
        data_dir: 数据目录
        
    Returns:
        (crypto, param_string, (train_returns, test_returns, train_perf, test_perf))
    """
    try:
        param_str = format_param_string(params)
        print(f"  正在回测 {crypto} - {param_str}")
        
        # 加载数据
        df_1m, df_S, df_B = load_data(
            int(params['window_S']), 
            int(params['window_B']), 
            data_dir,
            crypto
        )
        
        # 分割训练集和测试集
        df_1m_train, df_1m_test = split_train_test_data(df_1m, TEST_SET_START_DATE)
        df_S_train, df_S_test = split_train_test_data(df_S, TEST_SET_START_DATE)
        df_B_train, df_B_test = split_train_test_data(df_B, TEST_SET_START_DATE)
        
        # 确保数据对齐
        def align_data(df1, df2, df3):
            if len(df1) == 0 or len(df2) == 0 or len(df3) == 0:
                return df1, df2, df3
            min_start = max(df1.index[0], df2.index[0], df3.index[0])
            max_end = min(df1.index[-1], df2.index[-1], df3.index[-1])
            return df1[min_start:max_end], df2[min_start:max_end], df3[min_start:max_end]
        
        # 对齐训练集数据
        df_1m_train, df_S_train, df_B_train = align_data(df_1m_train, df_S_train, df_B_train)
        
        # 对齐测试集数据
        df_1m_test, df_S_test, df_B_test = align_data(df_1m_test, df_S_test, df_B_test)
        
        # 初始化返回值
        train_returns = pd.Series(dtype=float)
        test_returns = pd.Series(dtype=float)
        train_perf = {}
        test_perf = {}
        
        # 运行训练集回测
        if len(df_S_train) > max(params['volume_lookback_period'] + 1, params['cvd_smooth_window']):
            try:
                signals_train = run_strategy(df_1m_train, df_S_train, df_B_train, params)
                train_returns = calculate_returns(signals_train)
                train_perf = calculate_performance_metrics(train_returns)
            except Exception as e:
                print(f"    训练集回测失败: {e}")
                train_returns = pd.Series(dtype=float)
                train_perf = {}
        
        # 运行测试集回测
        if len(df_S_test) > max(params['volume_lookback_period'] + 1, params['cvd_smooth_window']):
            try:
                signals_test = run_strategy(df_1m_test, df_S_test, df_B_test, params)
                test_returns = calculate_returns(signals_test)
                test_perf = calculate_performance_metrics(test_returns)
            except Exception as e:
                print(f"    测试集回测失败: {e}")
                test_returns = pd.Series(dtype=float)
                test_perf = {}
        
        return crypto, param_str, (train_returns, test_returns, train_perf, test_perf)
        
    except Exception as e:
        print(f"  {crypto} 回测失败: {e}")
        return crypto, format_param_string(params), (pd.Series(dtype=float), pd.Series(dtype=float), {}, {})

def run_comprehensive_backtest(max_combinations_per_crypto: int = 10) -> Dict:
    """
    运行综合回测
    
    Args:
        max_combinations_per_crypto: 每个币种最多测试的参数组合数量
        
    Returns:
        所有币种的回测结果
    """
    print("Stop Hunt策略综合回测开始")
    print("=" * 80)
    
    # 创建结果目录
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 解析参数
    print("1. 解析参数文件...")
    if not os.path.exists(PARAMS_FILE):
        print(f"错误: 参数文件 {PARAMS_FILE} 不存在")
        return {}
    
    param_ranges = parse_params_file(PARAMS_FILE)
    print(f"参数范围: {param_ranges}")
    
    # 生成有效参数组合
    print("\n2. 生成有效参数组合...")
    valid_combinations = generate_param_combinations(param_ranges)
    print(f"共生成 {len(valid_combinations)} 个有效参数组合")
    
    # 按组合类型分组
    combinations_by_type = {}
    for combo in valid_combinations:
        combo_type = combo.get('combo_name', 'Unknown')
        if combo_type not in combinations_by_type:
            combinations_by_type[combo_type] = []
        combinations_by_type[combo_type].append(combo)
    
    for combo_type, combos in combinations_by_type.items():
        window_info = WINDOW_COMBINATIONS.get(combo_type, {})
        print(f"  组合{combo_type} ({window_info.get('description', '')}): {len(combos)} 个参数组合")
    
    # 限制测试数量
    if len(valid_combinations) > max_combinations_per_crypto:
        print(f"限制测试数量为前 {max_combinations_per_crypto} 个组合")
        valid_combinations = valid_combinations[:max_combinations_per_crypto]
    
    # 运行多币种回测
    print(f"\n3. 开始多币种回测...")
    all_results = {}
    
    for crypto in SUPPORTED_CRYPTOS:
        print(f"\n正在处理 {crypto}...")
        
        # 检查数据文件是否存在
        data_files_exist = True
        for window in [1, 5, 15, 60, 240]:  # 检查关键时间框架
            file_path = os.path.join(DATA_DIR, f'{crypto}USDT_SPOT_{window}m.h5')
            if not os.path.exists(file_path):
                print(f"  警告: 数据文件不存在: {file_path}")
                data_files_exist = False
        
        if not data_files_exist:
            print(f"  跳过 {crypto} - 缺少必要的数据文件")
            continue
        
        crypto_results = {}
        
        for i, params in enumerate(valid_combinations):
            try:
                crypto, param_str, result_data = run_single_crypto_backtest(crypto, params, DATA_DIR)
                
                train_returns, test_returns, train_perf, test_perf = result_data
                
                # 检查是否有有效结果
                has_valid_result = (
                    (len(train_returns) > 0 and train_returns.sum() != 0) or
                    (len(test_returns) > 0 and test_returns.sum() != 0)
                )
                
                if has_valid_result:
                    crypto_results[param_str] = result_data
                    print(f"    完成 - 训练集收益: {train_perf.get('total_return', 0):.2%}, 测试集收益: {test_perf.get('total_return', 0):.2%}")
                else:
                    print(f"    跳过 - 无有效信号")
                    
            except Exception as e:
                print(f"    错误: {e}")
                continue
        
        if crypto_results:
            all_results[crypto] = crypto_results
            print(f"  {crypto} 完成 - 有效结果: {len(crypto_results)} 个")
        else:
            print(f"  {crypto} 完成 - 无有效结果")
    
    return all_results

def main():
    """主函数"""
    print("Stop Hunt策略 - 多币种综合回测程序")
    print("=" * 80)
    
    # 显示配置信息
    print("配置信息:")
    print(f"  测试集开始日期: {TEST_SET_START_DATE}")
    print(f"  支持的币种: {', '.join(SUPPORTED_CRYPTOS)}")
    print(f"  窗口组合: {list(WINDOW_COMBINATIONS.keys())}")
    print(f"  固定参数: {FIXED_PARAMS}")
    print(f"  数据目录: {DATA_DIR}")
    print(f"  结果目录: {RESULTS_DIR}")
    
    # 运行回测
    all_results = run_comprehensive_backtest(max_combinations_per_crypto=15)
    
    # 生成结果
    if all_results:
        print(f"\n4. 生成可视化结果...")
        
        # 创建汇总可视化
        create_summary_visualization(all_results, RESULTS_DIR)
        
        # 打印结果摘要
        print_results_summary(all_results)
        
        # 保存结果到文件
        results_summary_path = os.path.join(RESULTS_DIR, "results_summary.txt")
        with open(results_summary_path, 'w', encoding='utf-8') as f:
            f.write("Stop Hunt策略 - 多币种回测结果摘要\n")
            f.write("=" * 80 + "\n\n")
            
            for crypto in SUPPORTED_CRYPTOS:
                if crypto not in all_results:
                    f.write(f"{crypto}: 无有效结果\n\n")
                    continue
                    
                f.write(f"{crypto} 回测结果:\n")
                f.write("-" * 60 + "\n")
                
                results = all_results[crypto]
                for param_str, result_data in results.items():
                    train_returns, test_returns, train_perf, test_perf = result_data
                    f.write(f"参数: {param_str}\n")
                    f.write(f"  训练集 - 收益: {train_perf.get('total_return', 0):.2%}, 夏普: {train_perf.get('sharpe_ratio', 0):.2f}\n")
                    f.write(f"  测试集 - 收益: {test_perf.get('total_return', 0):.2%}, 夏普: {test_perf.get('sharpe_ratio', 0):.2f}\n")
                    f.write("\n")
                f.write("\n")
        
        print(f"结果摘要已保存到: {results_summary_path}")
        print("\n综合回测完成! 请查看生成的图表和结果文件。")
        
    else:
        print("\n未生成有效结果。")
        print("建议:")
        print("1. 检查数据文件是否存在且格式正确")
        print("2. 调整参数阈值（降低入场条件的严格程度）")
        print("3. 检查策略逻辑和数据质量")
        print("4. 扩大测试时间范围")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Stop Hunt策略回测运行器
批量测试不同参数组合，生成累积收益对比图
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
from datetime import datetime
import matplotlib.dates as mdates
from typing import Dict, List, Tuple

# 导入本地模块
from strategy import run_strategy, calculate_returns
from utils import (
    parse_params_file, 
    generate_param_combinations,
    load_data,
    calculate_performance_metrics,
    format_param_string,
    print_param_summary
)

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def run_single_backtest(params: Dict, data_dir: str, start_date: str = None, end_date: str = None) -> Tuple[pd.Series, Dict]:
    """
    运行单个参数组合的回测
    
    Args:
        params: 策略参数
        data_dir: 数据目录
        start_date: 开始日期
        end_date: 结束日期
        
    Returns:
        (收益率序列, 性能指标)
    """
    try:
        # 加载数据
        df_1m, df_S, df_B = load_data(
            int(params['window_S']), 
            int(params['window_B']), 
            data_dir
        )
        
        # 时间过滤
        if start_date:
            df_1m = df_1m[df_1m.index >= start_date]
            df_S = df_S[df_S.index >= start_date]
            df_B = df_B[df_B.index >= start_date]
        
        if end_date:
            df_1m = df_1m[df_1m.index <= end_date]
            df_S = df_S[df_S.index <= end_date]
            df_B = df_B[df_B.index <= end_date]
        
        # 确保数据对齐
        min_start = max(df_1m.index[0], df_S.index[0], df_B.index[0])
        max_end = min(df_1m.index[-1], df_S.index[-1], df_B.index[-1])
        
        df_1m = df_1m[min_start:max_end]
        df_S = df_S[min_start:max_end]
        df_B = df_B[min_start:max_end]
        
        print(f"数据时间范围: {min_start} 到 {max_end}")
        print(f"数据点数: 1m={len(df_1m)}, {int(params['window_S'])}m={len(df_S)}, {int(params['window_B'])}m={len(df_B)}")
        
        # 运行策略
        signals = run_strategy(df_1m, df_S, df_B, params)
        
        # 计算收益率
        returns = calculate_returns(signals)
        
        # 计算性能指标
        performance = calculate_performance_metrics(returns)
        
        return returns, performance
        
    except Exception as e:
        print(f"回测失败: {e}")
        return pd.Series(dtype=float), {}

def plot_cumulative_returns_comparison(results: Dict, save_path: str = None) -> None:
    """
    绘制累积收益曲线对比图
    
    Args:
        results: 回测结果字典 {param_string: (returns, performance)}
        save_path: 保存路径
    """
    plt.figure(figsize=(15, 10))
    
    # 颜色映射
    colors = plt.cm.tab20(np.linspace(0, 1, len(results)))
    
    legend_entries = []
    
    for i, (param_str, (returns, performance)) in enumerate(results.items()):
        if len(returns) > 0 and returns.sum() != 0:
            # 计算累积收益
            cum_returns = (1 + returns).cumprod()
            
            # 绘制曲线
            plt.plot(cum_returns.index, cum_returns.values, 
                    color=colors[i], 
                    alpha=0.7, 
                    linewidth=1.5,
                    label=f"{param_str} (总收益:{performance.get('total_return', 0):.1%})")
            
            legend_entries.append((param_str, performance))
    
    # 设置图表
    plt.title('Stop Hunt策略 - 不同参数组合的累积收益对比', fontsize=16, fontweight='bold')
    plt.xlabel('时间', fontsize=12)
    plt.ylabel('累积收益', fontsize=12)
    
    # 格式化x轴
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    
    # 添加网格
    plt.grid(True, alpha=0.3)
    
    # 添加基准线
    plt.axhline(y=1, color='black', linestyle='--', alpha=0.5, label='基准线 (0%收益)')
    
    # 设置图例
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存: {save_path}")
    
    plt.show()

def print_performance_summary(results: Dict) -> None:
    """
    打印性能摘要表
    
    Args:
        results: 回测结果字典
    """
    print("\n" + "=" * 100)
    print("策略性能摘要")
    print("=" * 100)
    
    # 创建性能表格
    performance_data = []
    
    for param_str, (returns, performance) in results.items():
        if performance:
            performance_data.append({
                '参数组合': param_str[:50] + "..." if len(param_str) > 50 else param_str,
                '总收益率': f"{performance.get('total_return', 0):.2%}",
                '年化收益率': f"{performance.get('annual_return', 0):.2%}",
                '夏普比率': f"{performance.get('sharpe_ratio', 0):.2f}",
                '最大回撤': f"{performance.get('max_drawdown', 0):.2%}",
                '交易次数': performance.get('num_trades', 0)
            })
    
    # 转换为DataFrame并显示
    if performance_data:
        df_performance = pd.DataFrame(performance_data)
        
        # 按总收益率排序
        df_performance['总收益率_数值'] = [float(x.strip('%'))/100 for x in df_performance['总收益率']]
        df_performance = df_performance.sort_values('总收益率_数值', ascending=False)
        df_performance = df_performance.drop('总收益率_数值', axis=1)
        
        print(df_performance.to_string(index=False))
        
        # 显示最佳参数组合
        if len(df_performance) > 0:
            best_params = df_performance.iloc[0]
            print(f"\n最佳参数组合:")
            print(f"参数: {best_params['参数组合']}")
            print(f"总收益率: {best_params['总收益率']}")
            print(f"夏普比率: {best_params['夏普比率']}")
            print(f"最大回撤: {best_params['最大回撤']}")

def main():
    """主函数"""
    print("Stop Hunt策略批量回测开始")
    print("=" * 60)
    
    # 设置路径
    base_dir = "/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V0"
    params_file = os.path.join(base_dir, "params.txt")
    data_dir = os.path.join(base_dir, "dataset")
    results_dir = os.path.join(base_dir, "results")
    
    # 创建结果目录
    os.makedirs(results_dir, exist_ok=True)
    
    # 解析参数
    print("1. 解析参数文件...")
    param_ranges = parse_params_file(params_file)
    print_param_summary(param_ranges)
    
    # 生成有效参数组合
    print("\n2. 生成有效参数组合...")
    valid_combinations = generate_param_combinations(param_ranges)
    print(f"共生成 {len(valid_combinations)} 个有效参数组合")
    
    # 限制测试数量（可选）
    max_tests = 20  # 限制最多测试20个组合
    if len(valid_combinations) > max_tests:
        print(f"限制测试数量为前 {max_tests} 个组合")
        valid_combinations = valid_combinations[:max_tests]
    
    # 运行回测
    print(f"\n3. 开始批量回测 ({len(valid_combinations)} 个组合)...")
    results = {}
    
    for i, params in enumerate(valid_combinations):
        param_str = format_param_string(params)
        print(f"\n进度 [{i+1}/{len(valid_combinations)}] 测试参数: {param_str}")
        
        returns, performance = run_single_backtest(
            params, 
            data_dir,
            start_date='2022-01-01',  # 可以设置测试时间范围
            end_date='2024-12-31'
        )
        
        if len(returns) > 0:
            results[param_str] = (returns, performance)
            print(f"完成 - 总收益: {performance.get('total_return', 0):.2%}")
        else:
            print("跳过 - 无有效信号")
    
    # 生成结果
    if results:
        print(f"\n4. 生成结果 ({len(results)} 个有效结果)...")
        
        # 绘制对比图
        plot_save_path = os.path.join(results_dir, "cumulative_returns_comparison.png")
        plot_cumulative_returns_comparison(results, plot_save_path)
        
        # 打印性能摘要
        print_performance_summary(results)
        
        print("\n回测完成!")
    else:
        print("\n未生成有效结果，请检查参数设置和数据")

if __name__ == "__main__":
    main()
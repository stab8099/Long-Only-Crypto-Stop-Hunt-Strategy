#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stop Hunt Strategy - Complete Backtest System with Entry and Exit Conditions
结合入场和出场条件的完整回测系统，支持参数优化

Features:
1. 数据频率：1分钟
2. 小周期：近5天（7200分钟）
3. 大周期：5-65天（7200-93600分钟）
4. 固定仓位：每次投入1元
5. 参数网格搜索优化
"""

import pandas as pd
import numpy as np
import warnings
import sys
import os
import time
from tqdm import tqdm

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入入场信号检测模块
from strategy_entry_1m import (
    check_long_entry_conditions,
    check_short_entry_conditions
)

warnings.filterwarnings('ignore')

# =============================================================================
# 数据加载和预处理
# =============================================================================

def load_and_prepare_data(file_path: str, start_date: str = '2023-01-01') -> pd.DataFrame:
    """
    加载数据并计算必要的技术指标
    
    Args:
        file_path: H5文件路径
        start_date: 回测开始日期
        
    Returns:
        准备好的DataFrame
    """
    print(f"加载数据文件: {file_path}")
    
    # 读取H5文件
    df = pd.read_hdf(file_path)
    
    # 筛选时间范围
    df = df[df.index >= start_date].copy()
    print(f"数据时间范围: {df.index[0]} 至 {df.index[-1]}")
    print(f"数据总量: {len(df)} 条记录")
    
    # 计算taker_sell_volume
    df['taker_sell_volume'] = df['volume'] - df['taker_buy_volume']
    
    # 计算CVD (Cumulative Volume Delta)
    df['cvd'] = (df['taker_buy_volume'] - df['taker_sell_volume']).cumsum()
    
    # 计算移动平均线（用于bias计算）
    ma_period = 720  # 12小时移动平均
    df['ma'] = df['close'].rolling(window=ma_period, min_periods=1).mean()
    
    # 计算bias指标
    df['bias'] = (df['close'] - df['ma']) / df['ma'] * 100
    
    # 计算bias的布林带（用于出场判断）
    bb_period = 480  # 8小时布林带
    bb_std = 2  # 标准差倍数
    
    df['bias_ma'] = df['bias'].rolling(window=bb_period, min_periods=1).mean()
    df['bias_std'] = df['bias'].rolling(window=bb_period, min_periods=1).std()
    
    df['bias_upper_exit'] = df['bias_ma'] + bb_std * df['bias_std']
    df['bias_lower_exit'] = df['bias_ma'] - bb_std * df['bias_std']
    
    # 填充NaN值
    df.fillna(method='ffill', inplace=True)
    
    return df

# =============================================================================
# 出场条件检测
# =============================================================================

def check_long_exit_conditions(df: pd.DataFrame, i: int) -> bool:
    """
    检查多头出场条件
    
    Args:
        df: 数据DataFrame
        i: 当前索引位置
        
    Returns:
        是否满足多头出场条件
    """
    # 使用当前1分钟bias数据
    current_bias = df['bias'].iloc[i]
    
    # 当前布林下轨
    bias_lower_exit = df['bias_lower_exit'].iloc[i]
    
    # 多头出场条件：bias跌破下轨
    return current_bias < bias_lower_exit

def check_short_exit_conditions(df: pd.DataFrame, i: int) -> bool:
    """
    检查空头出场条件
    
    Args:
        df: 数据DataFrame
        i: 当前索引位置
        
    Returns:
        是否满足空头出场条件
    """
    # 使用当前1分钟bias数据
    current_bias = df['bias'].iloc[i]
    
    # 当前布林上轨
    bias_upper_exit = df['bias_upper_exit'].iloc[i]
    
    # 空头出场条件：bias突破上轨
    return current_bias > bias_upper_exit

# =============================================================================
# 回测核心逻辑
# =============================================================================

class BacktestEngine:
    """回测引擎类"""
    
    def __init__(self, initial_capital: float = 10.0, position_size: float = 1.0):
        """
        初始化回测引擎
        
        Args:
            initial_capital: 初始资金
            position_size: 每次固定投入金额
        """
        self.initial_capital = initial_capital
        self.position_size = position_size
        self.reset()
    
    def reset(self):
        """重置回测状态"""
        self.capital = self.initial_capital
        self.positions = []  # 持仓记录
        self.trades = []  # 交易记录
        self.equity_curve = []  # 权益曲线
        self.current_position = None  # 当前持仓
    
    def run_backtest(self, df: pd.DataFrame, params: dict) -> dict:
        """
        运行回测
        
        Args:
            df: 准备好的数据
            params: 策略参数
            
        Returns:
            回测结果字典
        """
        self.reset()
        
        # 需要的最小数据量（65天）
        min_bars = 65 * 1440
        
        # 遍历数据 - 每分钟检查一次信号，确保精确捕捉所有交易机会
        step_size = 1  # 逐分钟检查，不错过任何交易信号
        
        # 计算总迭代次数用于进度显示
        total_iterations = (len(df) - min_bars) // step_size
        print(f"开始回测: 共需检查 {total_iterations:,} 个时间点")
        print(f"预计运行时间: {total_iterations * 0.001 / 60:.1f} - {total_iterations * 0.005 / 60:.1f} 分钟")
        
        for iteration_count, i in enumerate(range(min_bars, len(df), step_size)):
            current_time = df.index[i]
            current_price = df['close'].iloc[i]
            
            # 每处理10000个数据点显示一次进度
            if iteration_count % 10000 == 0 and iteration_count > 0:
                progress = iteration_count / total_iterations * 100
                print(f"  进度: {progress:.1f}% ({iteration_count:,}/{total_iterations:,})")
            
            # 记录当前权益
            if self.current_position:
                # 计算浮动盈亏
                if self.current_position['direction'] == 'long':
                    pnl = (current_price - self.current_position['entry_price']) / self.current_position['entry_price']
                else:  # short
                    pnl = (self.current_position['entry_price'] - current_price) / self.current_position['entry_price']
                current_equity = self.capital + self.position_size * pnl
            else:
                current_equity = self.capital
            
            self.equity_curve.append({
                'time': current_time,
                'equity': current_equity
            })
            
            # 如果有持仓，检查出场条件
            if self.current_position:
                should_exit = False
                
                if self.current_position['direction'] == 'long':
                    should_exit = check_long_exit_conditions(df, i)
                else:  # short
                    should_exit = check_short_exit_conditions(df, i)
                
                if should_exit:
                    # 在下一分钟执行出场
                    if i + 1 < len(df):
                        exit_price = df['close'].iloc[i + 1]
                        exit_time = df.index[i + 1]
                        
                        # 计算盈亏
                        if self.current_position['direction'] == 'long':
                            pnl = (exit_price - self.current_position['entry_price']) / self.current_position['entry_price']
                        else:  # short
                            pnl = (self.current_position['entry_price'] - exit_price) / self.current_position['entry_price']
                        
                        # 更新资金
                        self.capital += self.position_size * pnl
                        
                        # 记录交易
                        self.trades.append({
                            'entry_time': self.current_position['entry_time'],
                            'entry_price': self.current_position['entry_price'],
                            'exit_time': exit_time,
                            'exit_price': exit_price,
                            'direction': self.current_position['direction'],
                            'pnl': pnl,
                            'capital_after': self.capital
                        })
                        
                        # 清空持仓
                        self.current_position = None
            
            # 如果没有持仓，检查入场条件
            elif self.capital >= self.position_size:  # 确保有足够资金
                # 准备数据切片
                df_slice = df.iloc[:i+1].copy()
                
                # 检查多头入场条件
                if check_long_entry_conditions(df_slice, params):
                    # 在下一分钟执行入场
                    if i + 1 < len(df):
                        entry_price = df['close'].iloc[i + 1]
                        entry_time = df.index[i + 1]
                        
                        self.current_position = {
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'direction': 'long'
                        }
                
                # 检查空头入场条件（只有在没有多头信号时）
                elif check_short_entry_conditions(df_slice, params):
                    # 在下一分钟执行入场
                    if i + 1 < len(df):
                        entry_price = df['close'].iloc[i + 1]
                        entry_time = df.index[i + 1]
                        
                        self.current_position = {
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'direction': 'short'
                        }
        
        # 计算性能指标
        results = self.calculate_performance_metrics()
        results['params'] = params
        
        return results
    
    def calculate_performance_metrics(self) -> dict:
        """
        计算性能指标
        
        Returns:
            性能指标字典
        """
        metrics = {}
        
        # 基础指标
        metrics['total_trades'] = len(self.trades)
        metrics['final_capital'] = self.capital
        metrics['total_return'] = (self.capital - self.initial_capital) / self.initial_capital
        
        if len(self.trades) > 0:
            # 计算胜率
            winning_trades = [t for t in self.trades if t['pnl'] > 0]
            metrics['win_rate'] = len(winning_trades) / len(self.trades)
            
            # 计算平均盈亏
            pnls = [t['pnl'] for t in self.trades]
            metrics['avg_pnl'] = np.mean(pnls)
            
            # 计算盈亏比
            winning_pnls = [t['pnl'] for t in winning_trades]
            losing_pnls = [t['pnl'] for t in self.trades if t['pnl'] <= 0]
            
            if len(winning_pnls) > 0 and len(losing_pnls) > 0:
                metrics['profit_factor'] = abs(np.mean(winning_pnls) / np.mean(losing_pnls))
            else:
                metrics['profit_factor'] = 0
            
            # 计算最大回撤
            equity_df = pd.DataFrame(self.equity_curve)
            equity_df['cummax'] = equity_df['equity'].cummax()
            equity_df['drawdown'] = (equity_df['equity'] - equity_df['cummax']) / equity_df['cummax']
            metrics['max_drawdown'] = equity_df['drawdown'].min()
            
            # 计算夏普比率（假设无风险利率为0）
            if len(pnls) > 1:
                metrics['sharpe_ratio'] = np.mean(pnls) / np.std(pnls) * np.sqrt(252 * 1440)  # 年化
            else:
                metrics['sharpe_ratio'] = 0
        else:
            metrics['win_rate'] = 0
            metrics['avg_pnl'] = 0
            metrics['profit_factor'] = 0
            metrics['max_drawdown'] = 0
            metrics['sharpe_ratio'] = 0
        
        return metrics

# =============================================================================
# 参数优化
# =============================================================================

def run_parameter_optimization(df: pd.DataFrame) -> pd.DataFrame:
    """
    运行参数优化
    
    Args:
        df: 准备好的数据
        
    Returns:
        包含所有参数组合结果的DataFrame
    """
    # 定义参数范围
    param_ranges = {
        'rebound_threshold': [0.005], # 0.005, 0.007, 0.01, 0.02, 0.03
        'volume_multiplier': [1.3], # 1.2, 1.3, 1.4, 1.6, 2, 2.5
        'taker_buy_ratio_threshold': [0.53] # 0.53, 0.55, 0.6, 0.65
    }
    
    # 固定参数
    fixed_params = {
        'volume_lookback_period': 20,
        'cvd_smooth_window': 3
    }
    
    # 生成所有参数组合
    param_combinations = []
    for rebound in param_ranges['rebound_threshold']:
        for volume_mult in param_ranges['volume_multiplier']:
            for taker_ratio in param_ranges['taker_buy_ratio_threshold']:
                params = {
                    'rebound_threshold': rebound,
                    'volume_multiplier': volume_mult,
                    'taker_buy_ratio_threshold': taker_ratio,
                    'taker_sell_ratio_threshold': taker_ratio,  # 对称设置
                    **fixed_params
                }
                param_combinations.append(params)
    
    print(f"总共需要测试 {len(param_combinations)} 个参数组合")
    
    # 初始化回测引擎
    engine = BacktestEngine(initial_capital=10.0, position_size=1.0)
    
    # 运行所有参数组合
    results = []
    
    # 测试所有参数组合
    test_combinations = param_combinations
    print(f"完整模式：测试所有 {len(test_combinations)} 个参数组合")
    print(f"预计运行时间：约 {len(test_combinations) * 2 / 60:.1f} 分钟")
    
    for params in tqdm(test_combinations, desc="参数优化进度"):
        try:
            result = engine.run_backtest(df, params)
            results.append(result)
        except Exception as e:
            print(f"参数组合 {params} 回测失败: {e}")
            continue
    
    # 转换为DataFrame
    results_df = pd.DataFrame(results)
    
    # 按累积收益排序
    results_df = results_df.sort_values('total_return', ascending=False)
    
    return results_df

# =============================================================================
# 主程序
# =============================================================================

def main(fast_mode=False):
    """
    主程序入口
    
    Args:
        fast_mode: 是否使用快速模式（适用于大数据集）
    """
    
    # 文件路径
    data_file = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V0/dataset/BTCUSDT_SPOT.h5'
    
    # 加载和准备数据
    print("=" * 60)
    print("Stop Hunt Strategy - 参数优化回测系统")
    print("=" * 60)
    
    # 加载完整数据
    start_time = time.time()
    df = load_and_prepare_data(data_file, start_date='2023-01-01')
    print(f"完整数据加载完成，共 {len(df)} 条记录")
    print(f"数据加载耗时: {time.time() - start_time:.2f} 秒")
    
    # 运行参数优化
    print("\n开始参数优化...")
    optimization_start = time.time()
    results_df = run_parameter_optimization(df)
    optimization_time = time.time() - optimization_start
    print(f"\n参数优化完成，总耗时: {optimization_time:.2f} 秒")
    
    # 显示TOP 10结果
    print("\n" + "=" * 60)
    print("TOP 10 最佳参数组合")
    print("=" * 60)
    
    # 展开params字典为单独的列以便显示
    display_df = results_df.copy()
    for key in ['rebound_threshold', 'volume_multiplier', 'taker_buy_ratio_threshold']:
        display_df[key] = display_df['params'].apply(lambda x: x[key])
    
    top10 = display_df.head(10)
    for idx, (i, row) in enumerate(top10.iterrows(), 1):
        print(f"\n排名 {idx}:")
        print(f"  累积收益: {row['total_return']:.2%}")
        print(f"  最大回撤: {row['max_drawdown']:.2%}")
        print(f"  胜率: {row['win_rate']:.2%}")
        print(f"  交易次数: {row['total_trades']}")
        print(f"  夏普比率: {row['sharpe_ratio']:.2f}")
        print(f"  参数:")
        print(f"    - rebound_threshold: {row['rebound_threshold']}")
        print(f"    - volume_multiplier: {row['volume_multiplier']}")
        print(f"    - taker_buy_ratio_threshold: {row['taker_buy_ratio_threshold']}")
    
    # 保存结果
    output_file = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V0/backtest_results.csv'
    
    # 准备保存的数据
    save_df = results_df.copy()
    
    # 展开params字典为单独的列
    for key in ['rebound_threshold', 'volume_multiplier', 'taker_buy_ratio_threshold']:
        save_df[key] = save_df['params'].apply(lambda x: x[key])
    
    # 删除params列
    save_df = save_df.drop('params', axis=1)
    
    # 保存到CSV
    save_df.to_csv(output_file, index=False)
    print(f"\n结果已保存至: {output_file}")
    
    # 显示统计信息
    print("\n" + "=" * 60)
    print("整体统计")
    print("=" * 60)
    print(f"盈利策略数量: {len(results_df[results_df['total_return'] > 0])}")
    print(f"亏损策略数量: {len(results_df[results_df['total_return'] <= 0])}")
    print(f"平均收益率: {results_df['total_return'].mean():.2%}")
    print(f"最佳收益率: {results_df['total_return'].max():.2%}")
    print(f"最差收益率: {results_df['total_return'].min():.2%}")
    
    # 添加使用说明
    print("\n" + "=" * 60)
    print("使用说明")
    print("=" * 60)
    print("1. 当前版本特性：")
    print("   - 使用2023年1月1日以后的完整数据（超过135万条）")
    print("   - 每分钟精确检查一次信号（逐根K线检查）")
    print("   - 当前仅测试1个参数组合（可在第344-348行修改）")
    print("\n2. 性能提示：")
    print("   - 逐分钟检查会显著增加运行时间")
    print("   - 但能确保不错过任何交易信号")
    print("   - 建议在高性能机器上运行完整回测")
    print("\n3. 关键参数说明：")
    print("   - rebound_threshold: 反弹阈值")
    print("   - volume_multiplier: 成交量放大倍数")
    print("   - taker_buy_ratio_threshold: 主买比例阈值")
    print("\n4. 如果没有交易产生，可能的原因：")
    print("   - 策略条件过于严格")
    print("   - 测试期间市场条件不符合策略逻辑")
    print("   - 需要调整参数范围")
    
    print(f"\n5. 性能统计：")
    total_time = time.time() - start_time
    print(f"   - 总运行时间: {total_time:.2f} 秒")
    print(f"   - 数据处理量: {len(df):,} 条记录")
    print(f"   - 参数组合数: {len(results_df)}")
    if len(results_df) > 0:
        print(f"   - 平均每组合耗时: {optimization_time / len(results_df):.2f} 秒")
    
    return results_df

if __name__ == "__main__":
    results = main()
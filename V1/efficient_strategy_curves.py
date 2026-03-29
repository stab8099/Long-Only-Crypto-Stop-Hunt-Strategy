#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高效版策略收益曲线分析器
优化版本，减少内存使用，提高处理速度
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import os
import glob
import re
from pathlib import Path

# 设置图形后端
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.switch_backend('Agg')  # 使用非交互式后端

def parse_filename(filename):
    """从CSV文件名中提取参数信息"""
    pattern = r'BTCUSDT_B(\d+)_S(\d+)_C([\d.]+)_optimized\.csv'
    match = re.match(pattern, filename)
    
    if match:
        return {
            'B': int(match.group(1)),
            'S': int(match.group(2)), 
            'C': float(match.group(3))
        }
    return None

def calculate_strategy_metrics(csv_path, investment_per_trade=1.0, initial_capital=10.0):
    """
    快速计算策略的关键指标，不保存完整时间序列
    """
    try:
        # 只读取需要的列
        df = pd.read_csv(csv_path, usecols=['entry_reason', 'entry_price', 'leave_price', 'entry_time'])
        
        # 快速数据清理
        df = df.dropna()
        df = df[(df['entry_price'] > 0) & (df['leave_price'] > 0)]
        
        if len(df) == 0:
            return None
        
        # 计算收益率
        is_long = df['entry_reason'] == 'long'
        return_rates = np.where(
            is_long,
            (df['leave_price'] - df['entry_price']) / df['entry_price'],
            (df['entry_price'] - df['leave_price']) / df['entry_price']
        )
        
        # 计算累计收益
        profit_loss = return_rates * investment_per_trade
        cumulative_profit = np.cumsum(profit_loss)
        final_capital = initial_capital + cumulative_profit[-1]
        
        # 计算总收益率
        total_return = (final_capital - initial_capital) / initial_capital
        
        # 计算最大回撤
        cumulative_capital = initial_capital + cumulative_profit
        peak = np.maximum.accumulate(cumulative_capital)
        drawdown = (cumulative_capital - peak) / peak
        max_drawdown = np.min(drawdown)
        
        # 计算胜率
        win_rate = np.sum(return_rates > 0) / len(return_rates)
        
        return {
            'trade_count': len(df),
            'final_capital': final_capital,
            'total_return': total_return,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'avg_return_per_trade': np.mean(return_rates)
        }
        
    except Exception as e:
        return None

def process_strategies_batch(transactions_dir):
    """批量处理所有策略文件"""
    
    csv_files = glob.glob(os.path.join(transactions_dir, "*.csv"))
    print(f"Found {len(csv_files)} CSV files")
    
    results = []
    
    for i, csv_file in enumerate(csv_files, 1):
        filename = os.path.basename(csv_file)
        params = parse_filename(filename)
        
        if params is None:
            continue
        
        print(f"[{i:2d}/{len(csv_files)}] Processing: B{params['B']}_S{params['S']}_C{params['C']}", end=" ... ")
        
        metrics = calculate_strategy_metrics(csv_file)
        
        if metrics:
            results.append({
                'strategy_name': f"B{params['B']}_S{params['S']}_C{params['C']}",
                'B': params['B'],
                'S': params['S'],
                'C': params['C'],
                **metrics
            })
            print(f"Done (Return:{metrics['total_return']:.1%})")
        else:
            print("Failed")
    
    return pd.DataFrame(results)

def create_detailed_curve_for_top_strategies(transactions_dir, top_strategies, n_strategies=10):
    """
    只为表现最好的几个策略创建详细的时间序列曲线
    """
    curves_data = {}
    
    print(f"\nGenerating detailed curves for top {n_strategies} strategies...")
    
    for i, row in top_strategies.head(n_strategies).iterrows():
        strategy_name = row['strategy_name']
        filename = f"BTCUSDT_{strategy_name}_optimized.csv"
        csv_path = os.path.join(transactions_dir, filename)
        
        if not os.path.exists(csv_path):
            continue
            
        print(f"Generating curve: {strategy_name}")
        
        try:
            # 读取并处理数据
            df = pd.read_csv(csv_path, usecols=['entry_reason', 'entry_price', 'leave_price', 'entry_time'])
            df = df.dropna()
            df = df[(df['entry_price'] > 0) & (df['leave_price'] > 0)]
            df['entry_time'] = pd.to_datetime(df['entry_time'])
            df = df.sort_values('entry_time')
            
            # 计算累计资金曲线
            is_long = df['entry_reason'] == 'long'
            return_rates = np.where(
                is_long,
                (df['leave_price'] - df['entry_price']) / df['entry_price'],
                (df['entry_price'] - df['leave_price']) / df['entry_price']
            )
            
            profit_loss = return_rates * 1.0  # 1元每笔交易
            cumulative_capital = 10.0 + np.cumsum(profit_loss)  # 初始10元
            
            # 为了减少数据点，每10个交易取1个点
            step = max(1, len(df) // 100)  # 最多100个点
            
            curves_data[strategy_name] = {
                'times': df['entry_time'].iloc[::step].values,
                'capital': cumulative_capital[::step],
                'total_return': row['total_return'],
                'max_drawdown': row['max_drawdown']
            }
            
        except Exception as e:
            print(f"  Failed to generate curve: {e}")
    
    return curves_data

def plot_top_strategies(curves_data, save_path=None):
    """绘制最佳策略的收益曲线"""
    
    if not curves_data:
        print("No curve data to plot")
        return
    
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # 使用不同颜色
    colors = plt.cm.tab20(np.linspace(0, 1, len(curves_data)))
    
    for i, (strategy_name, data) in enumerate(curves_data.items()):
        times = pd.to_datetime(data['times'])
        capital = data['capital']
        total_return = data['total_return']
        max_drawdown = data['max_drawdown']
        
        label = f"{strategy_name} (Return:{total_return:.1%}, Drawdown:{max_drawdown:.1%})"
        ax.plot(times, capital, color=colors[i], linewidth=2, label=label, alpha=0.8)
    
    # 添加基准线
    ax.axhline(y=10, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Initial Capital (10 CNY)')
    
    # 设置图形属性
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Cumulative Capital (CNY)', fontsize=12)
    ax.set_title('Stop Hunt Strategy - Top Parameter Combinations Performance\n(Initial Capital: 10 CNY, Fixed Investment Per Trade: 1 CNY)', 
                fontsize=14, fontweight='bold')
    
    # 格式化日期轴
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # 添加网格和图例
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Profit curves saved to: {save_path}")
    
    return fig

def main():
    """主函数"""
    print("=" * 70)
    print("Strategy Profit Curves Analyzer - Efficient Version")
    print("=" * 70)
    print(f"Analysis Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    transactions_dir = "transactions_optimized"
    
    if not os.path.exists(transactions_dir):
        print(f"Error: Directory not found {transactions_dir}")
        return
    
    # 第一步：快速计算所有策略的基本指标
    print("Step 1: Calculating basic metrics for all strategies...")
    results_df = process_strategies_batch(transactions_dir)
    
    if results_df.empty:
        print("No valid strategy data found")
        return
    
    # 按总收益率排序
    results_df = results_df.sort_values('total_return', ascending=False)
    
    print(f"\nSuccessfully analyzed {len(results_df)} strategy parameter combinations")
    print("\nStrategy Performance Summary (Sorted by return rate, Top 15):")
    print("-" * 100)
    
    # 显示汇总表
    display_columns = ['strategy_name', 'trade_count', 'final_capital', 'total_return', 
                      'max_drawdown', 'win_rate', 'avg_return_per_trade']
    
    for i, row in results_df.head(15).iterrows():
        print(f"{row['strategy_name']:<20} | "
              f"Trades:{row['trade_count']:4d} | "
              f"Capital:{row['final_capital']:8.4f} CNY | "
              f"Return:{row['total_return']:7.1%} | "
              f"Drawdown:{row['max_drawdown']:7.1%} | "
              f"Win Rate:{row['win_rate']:6.1%}")
    
    # 第二步：为最佳策略生成详细曲线
    print("\nStep 2: Generating detailed profit curves for top strategies...")
    curves_data = create_detailed_curve_for_top_strategies(transactions_dir, results_df, n_strategies=10)
    
    # 第三步：绘制图表
    print("\nStep 3: Plotting profit curves...")
    save_path = "top_strategies_profit_curves.png"
    fig = plot_top_strategies(curves_data, save_path)
    
    # 保存详细结果到CSV
    csv_save_path = "all_strategies_summary.csv"
    results_df.round(6).to_csv(csv_save_path, index=False, encoding='utf-8-sig')
    
    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print(f"Total strategies analyzed: {len(results_df)}")
    print(f"Best strategy: {results_df.iloc[0]['strategy_name']} (Return: {results_df.iloc[0]['total_return']:.2%})")
    print(f"Profit curves saved to: {save_path}")
    print(f"Detailed results saved to: {csv_save_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
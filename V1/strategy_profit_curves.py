#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略收益曲线分析器
根据transactions_optimized目录中的CSV文件，绘制不同参数组合下的策略总收益曲线
假定初始资金为10元，每次交易投入固定金额1元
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

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def parse_filename(filename):
    """
    从CSV文件名中提取参数信息
    
    参数:
    filename: CSV文件名，格式如 "BTCUSDT_B20160_S10080_C0.5_optimized.csv"
    
    返回:
    dict: 包含参数信息的字典 {'B': 20160, 'S': 10080, 'C': 0.5}
    """
    # 使用正则表达式提取参数
    pattern = r'BTCUSDT_B(\d+)_S(\d+)_C([\d.]+)_optimized\.csv'
    match = re.match(pattern, filename)
    
    if match:
        return {
            'B': int(match.group(1)),
            'S': int(match.group(2)), 
            'C': float(match.group(3))
        }
    else:
        return None

def calculate_fixed_investment_profit(csv_path, investment_per_trade=1.0, initial_capital=10.0):
    """
    计算固定投资金额的盈亏曲线
    
    参数:
    csv_path: CSV文件路径
    investment_per_trade: 每笔交易的固定投入金额（默认1元）
    initial_capital: 初始资金（默认10元）
    
    返回:
    tuple: (DataFrame包含时间和累计收益, 总收益率, 最大回撤)
    """
    try:
        # 读取CSV文件
        df = pd.read_csv(csv_path)
        
        # 检查必需的列
        required_columns = ['entry_reason', 'entry_price', 'leave_price', 'entry_time']
        if not all(col in df.columns for col in required_columns):
            return None, 0, 0
        
        # 数据预处理 - 只选择需要的列以节省内存
        df = df[required_columns].copy()
        df['entry_price'] = pd.to_numeric(df['entry_price'], errors='coerce')
        df['leave_price'] = pd.to_numeric(df['leave_price'], errors='coerce')
        df['entry_time'] = pd.to_datetime(df['entry_time'])
        
        # 删除无效数据
        df = df.dropna()
        df = df[(df['entry_price'] > 0) & (df['leave_price'] > 0)]
        
        if len(df) == 0:
            return None, 0, 0
        
        # 按时间排序
        df = df.sort_values('entry_time')
        
        # 计算收益率 - 向量化操作
        is_long = df['entry_reason'] == 'long'
        df['return_rate'] = np.where(
            is_long,
            (df['leave_price'] - df['entry_price']) / df['entry_price'],
            (df['entry_price'] - df['leave_price']) / df['entry_price']
        )
        
        # 计算累计资金
        profit_loss = df['return_rate'] * investment_per_trade
        cumulative_capital = initial_capital + profit_loss.cumsum()
        
        # 计算最大回撤
        peak = cumulative_capital.expanding().max()
        drawdown = (cumulative_capital - peak) / peak
        max_drawdown = drawdown.min()
        
        # 计算总收益率
        total_return = (cumulative_capital.iloc[-1] - initial_capital) / initial_capital
        
        # 返回精简的时间序列数据
        result_df = pd.DataFrame({
            'entry_time': df['entry_time'].values,
            'cumulative_capital': cumulative_capital.values
        })
        
        return result_df, total_return, max_drawdown
        
    except Exception as e:
        return None, 0, 0

def process_all_strategies(transactions_dir):
    """
    处理所有CSV文件，计算各策略的收益曲线
    
    参数:
    transactions_dir: transactions_optimized目录路径
    
    返回:
    dict: 包含所有策略数据的字典
    """
    results = {}
    
    # 获取所有CSV文件
    csv_files = glob.glob(os.path.join(transactions_dir, "*.csv"))
    
    print(f"找到 {len(csv_files)} 个CSV文件")
    
    for csv_file in csv_files:
        filename = os.path.basename(csv_file)
        params = parse_filename(filename)
        
        if params is None:
            print(f"无法解析文件名: {filename}")
            continue
        
        print(f"处理策略: B={params['B']}, S={params['S']}, C={params['C']}", end=" ... ")
        
        # 计算收益曲线
        curve_data, total_return, max_drawdown = calculate_fixed_investment_profit(csv_file)
        
        if curve_data is not None:
            strategy_name = f"B{params['B']}_S{params['S']}_C{params['C']}"
            results[strategy_name] = {
                'params': params,
                'curve_data': curve_data,
                'total_return': total_return,
                'max_drawdown': max_drawdown,
                'filename': filename
            }
            print(f"完成 (收益:{total_return:.1%})")
        else:
            print("失败")
    
    print(f"成功处理 {len(results)} 个策略")
    return results

def plot_profit_curves(results, save_path=None):
    """
    绘制所有策略的收益曲线
    
    参数:
    results: 策略结果字典
    save_path: 图片保存路径（可选）
    """
    if not results:
        print("没有数据可以绘制")
        return
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(15, 10))
    
    # 颜色映射
    colors = plt.cm.tab20(np.linspace(0, 1, len(results)))
    
    # 绘制每个策略的曲线
    for i, (strategy_name, data) in enumerate(results.items()):
        curve_data = data['curve_data']
        total_return = data['total_return']
        max_drawdown = data['max_drawdown']
        
        # 绘制曲线
        label = f"{strategy_name} (收益:{total_return:.1%}, 回撤:{max_drawdown:.1%})"
        ax.plot(curve_data['entry_time'], curve_data['cumulative_capital'], 
                color=colors[i], linewidth=1.5, label=label, alpha=0.8)
    
    # 绘制初始资金基准线
    ax.axhline(y=10, color='black', linestyle='--', alpha=0.5, label='初始资金(10元)')
    
    # 设置图形属性
    ax.set_xlabel('时间', fontsize=12)
    ax.set_ylabel('累计资金 (元)', fontsize=12)
    ax.set_title('Stop Hunt策略 - 不同参数组合收益曲线对比\n(初始资金10元，每笔交易固定投入1元)', 
                fontsize=14, fontweight='bold')
    
    # 格式化x轴日期
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # 添加网格
    ax.grid(True, alpha=0.3)
    
    # 添加图例（放在图外）
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存到: {save_path}")
    
    # 显示图形
    plt.show()
    
    return fig

def generate_strategy_summary(results):
    """
    生成策略表现汇总表
    
    参数:
    results: 策略结果字典
    
    返回:
    DataFrame: 策略表现汇总表
    """
    summary_data = []
    
    for strategy_name, data in results.items():
        params = data['params']
        curve_data = data['curve_data']
        
        if len(curve_data) > 0:
            final_capital = curve_data['cumulative_capital'].iloc[-1]
            trade_count = len(curve_data)
            
            summary_data.append({
                '策略名称': strategy_name,
                'B参数': params['B'],
                'S参数': params['S'], 
                'C参数': params['C'],
                '交易次数': trade_count,
                '最终资金': f"{final_capital:.4f}元",
                '总收益率': f"{data['total_return']:.2%}",
                '最大回撤': f"{data['max_drawdown']:.2%}"
            })
    
    summary_df = pd.DataFrame(summary_data)
    
    # 按总收益率排序
    summary_df['收益率_数值'] = summary_df['总收益率'].str.rstrip('%').astype(float)
    summary_df = summary_df.sort_values('收益率_数值', ascending=False)
    summary_df = summary_df.drop('收益率_数值', axis=1)
    
    return summary_df

def main():
    """主函数"""
    print("=" * 80)
    print("策略收益曲线分析器")
    print("=" * 80)
    print(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 设置目录路径
    transactions_dir = "transactions_optimized"
    
    # 检查目录是否存在
    if not os.path.exists(transactions_dir):
        print(f"错误：找不到目录 {transactions_dir}")
        return
    
    # 处理所有策略
    results = process_all_strategies(transactions_dir)
    
    if not results:
        print("没有找到有效的策略数据")
        return
    
    print(f"\n成功分析了 {len(results)} 个策略参数组合")
    
    # 生成汇总表
    summary_df = generate_strategy_summary(results)
    print("\n策略表现汇总 (按收益率排序):")
    print(summary_df.to_string(index=False))
    
    # 绘制收益曲线
    save_path = "strategy_profit_curves_comparison.png"
    fig = plot_profit_curves(results, save_path)
    
    print("\n" + "=" * 80)
    print("分析完成!")
    print(f"共分析 {len(results)} 个策略组合")
    print(f"收益曲线图已保存为: {save_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
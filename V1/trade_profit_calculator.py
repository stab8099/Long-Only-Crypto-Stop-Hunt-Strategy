#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交易盈亏计算器
对于CSV文件中的每笔交易，固定投入1元，根据做多或做空以及入场价格和出场价格，计算出每笔交易的收益
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

def calculate_trade_profit(csv_path, investment_per_trade=1.0):
    """
    计算每笔交易的盈亏
    
    参数:
    csv_path: CSV文件路径
    investment_per_trade: 每笔交易的固定投入金额（默认1元）
    
    返回:
    DataFrame: 包含原数据和盈亏计算结果的数据框
    """
    
    print("=" * 80)
    print(f"交易盈亏计算器")
    print("=" * 80)
    print(f"文件路径: {csv_path}")
    print(f"每笔交易投入: {investment_per_trade} 元")
    print(f"计算时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 读取CSV文件
    try:
        df = pd.read_csv(csv_path)
        print(f"✓ 成功读取CSV文件，共 {len(df)} 条交易记录")
    except FileNotFoundError:
        print(f"✗ 错误：找不到文件 {csv_path}")
        return None
    except Exception as e:
        print(f"✗ 读取文件时出错: {e}")
        return None
    
    # 检查必需的列
    required_columns = ['entry_reason', 'entry_price', 'leave_price']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"✗ 错误：CSV文件缺少必需的列: {missing_columns}")
        return None
    
    print(f"✓ 数据列验证通过")
    
    # 数据预处理
    df = df.copy()
    
    # 确保价格列为数值类型
    df['entry_price'] = pd.to_numeric(df['entry_price'], errors='coerce')
    df['leave_price'] = pd.to_numeric(df['leave_price'], errors='coerce')
    
    # 检查是否有无效数据
    invalid_rows = df[df['entry_price'].isna() | df['leave_price'].isna() | 
                     (df['entry_price'] <= 0) | (df['leave_price'] <= 0)]
    
    if len(invalid_rows) > 0:
        print(f"⚠ 警告：发现 {len(invalid_rows)} 条无效数据（价格为空或非正数），将被跳过")
        df = df.dropna(subset=['entry_price', 'leave_price'])
        df = df[(df['entry_price'] > 0) & (df['leave_price'] > 0)]
    
    print(f"✓ 有效交易记录: {len(df)} 条")
    print()
    
    # 计算每笔交易的收益率
    print("计算交易收益...")
    
    # 对于做多(long)：收益率 = (出场价格 - 入场价格) / 入场价格
    # 对于做空(short)：收益率 = (入场价格 - 出场价格) / 入场价格
    df['return_rate'] = np.where(
        df['entry_reason'] == 'long',
        (df['leave_price'] - df['entry_price']) / df['entry_price'],  # 做多收益率
        (df['entry_price'] - df['leave_price']) / df['entry_price']   # 做空收益率
    )
    
    # 计算每笔交易的绝对收益（固定投入1元的情况下）
    df['profit_loss'] = df['return_rate'] * investment_per_trade
    
    # 计算累计收益
    df['cumulative_profit'] = df['profit_loss'].cumsum()
    
    # 标记盈利/亏损交易
    df['trade_result'] = np.where(df['profit_loss'] > 0, '盈利', 
                                np.where(df['profit_loss'] < 0, '亏损', '平手'))
    
    print("✓ 收益计算完成")
    print()
    
    return df

def generate_profit_analysis(df, investment_per_trade=1.0):
    """
    生成详细的盈亏分析报告
    
    参数:
    df: 包含盈亏计算结果的数据框
    investment_per_trade: 每笔交易的固定投入金额
    """
    
    print("=" * 50)
    print("交易盈亏分析报告")
    print("=" * 50)
    
    # 基本统计
    total_trades = len(df)
    profit_trades = len(df[df['profit_loss'] > 0])
    loss_trades = len(df[df['profit_loss'] < 0])
    breakeven_trades = len(df[df['profit_loss'] == 0])
    
    print(f"1. 交易概况:")
    print(f"   总交易数: {total_trades}")
    print(f"   盈利交易: {profit_trades} ({profit_trades/total_trades*100:.1f}%)")
    print(f"   亏损交易: {loss_trades} ({loss_trades/total_trades*100:.1f}%)")
    print(f"   平手交易: {breakeven_trades} ({breakeven_trades/total_trades*100:.1f}%)")
    print(f"   胜率: {profit_trades/total_trades*100:.2f}%")
    print()
    
    # 投入与收益
    total_investment = total_trades * investment_per_trade
    total_profit = df['profit_loss'].sum()
    total_return_rate = total_profit / total_investment * 100
    
    print(f"2. 投入与收益:")
    print(f"   总投入: {total_investment:.2f} 元")
    print(f"   总收益: {total_profit:.4f} 元")
    print(f"   总收益率: {total_return_rate:.4f}%")
    print(f"   最终累计收益: {df['cumulative_profit'].iloc[-1]:.4f} 元")
    print()
    
    # 收益统计
    avg_profit_per_trade = df['profit_loss'].mean()
    max_profit = df['profit_loss'].max()
    max_loss = df['profit_loss'].min()
    
    print(f"3. 收益统计:")
    print(f"   平均每笔收益: {avg_profit_per_trade:.6f} 元")
    print(f"   最大单笔盈利: {max_profit:.6f} 元 ({max_profit/investment_per_trade*100:.4f}%)")
    print(f"   最大单笔亏损: {max_loss:.6f} 元 ({max_loss/investment_per_trade*100:.4f}%)")
    print()
    
    # 分别统计做多和做空
    long_trades = df[df['entry_reason'] == 'long']
    short_trades = df[df['entry_reason'] == 'short']
    
    print(f"4. 按交易方向分析:")
    if len(long_trades) > 0:
        long_profit = long_trades['profit_loss'].sum()
        long_win_rate = len(long_trades[long_trades['profit_loss'] > 0]) / len(long_trades) * 100
        print(f"   做多交易:")
        print(f"     交易数: {len(long_trades)}")
        print(f"     总收益: {long_profit:.6f} 元")
        print(f"     胜率: {long_win_rate:.2f}%")
        print(f"     平均收益: {long_trades['profit_loss'].mean():.6f} 元")
    
    if len(short_trades) > 0:
        short_profit = short_trades['profit_loss'].sum()
        short_win_rate = len(short_trades[short_trades['profit_loss'] > 0]) / len(short_trades) * 100
        print(f"   做空交易:")
        print(f"     交易数: {len(short_trades)}")
        print(f"     总收益: {short_profit:.6f} 元")
        print(f"     胜率: {short_win_rate:.2f}%")
        print(f"     平均收益: {short_trades['profit_loss'].mean():.6f} 元")
    print()
    
    # 收益分布
    print(f"5. 收益分布:")
    profit_ranges = [
        (-float('inf'), -0.05, '大幅亏损(< -5%)'),
        (-0.05, -0.01, '小幅亏损(-5% ~ -1%)'),
        (-0.01, 0, '微亏(-1% ~ 0%)'),
        (0, 0.01, '微盈(0% ~ 1%)'),
        (0.01, 0.05, '小幅盈利(1% ~ 5%)'),
        (0.05, float('inf'), '大幅盈利(> 5%)')
    ]
    
    for min_val, max_val, label in profit_ranges:
        if min_val == -float('inf'):
            count = len(df[df['return_rate'] < max_val])
        elif max_val == float('inf'):
            count = len(df[df['return_rate'] >= min_val])
        else:
            count = len(df[(df['return_rate'] >= min_val) & (df['return_rate'] < max_val)])
        
        if count > 0:
            percentage = count / total_trades * 100
            print(f"   {label}: {count} 笔 ({percentage:.1f}%)")
    
    print()
    return total_profit, total_return_rate

def export_results(df, csv_path, output_suffix="_with_profits"):
    """
    导出结果到新的CSV文件
    
    参数:
    df: 包含盈亏计算结果的数据框
    csv_path: 原CSV文件路径
    output_suffix: 输出文件后缀
    """
    
    # 生成输出文件路径
    base_path = os.path.splitext(csv_path)[0]
    output_path = f"{base_path}{output_suffix}.csv"
    
    # 选择要输出的列（原始数据 + 计算结果）
    output_columns = list(df.columns)
    
    # 确保关键的计算列在最后
    calc_columns = ['return_rate', 'profit_loss', 'cumulative_profit', 'trade_result']
    other_columns = [col for col in output_columns if col not in calc_columns]
    final_columns = other_columns + [col for col in calc_columns if col in output_columns]
    
    # 导出到CSV
    try:
        df[final_columns].to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"✓ 结果已导出到: {output_path}")
        return output_path
    except Exception as e:
        print(f"✗ 导出文件时出错: {e}")
        return None

def main():
    """主函数"""
    
    # 默认CSV文件路径
    default_csv_path = "transactions_optimized/BTCUSDT_B20160_S1440_C1.0_optimized.csv"
    
    # 检查文件是否存在
    if not os.path.exists(default_csv_path):
        print(f"默认文件不存在: {default_csv_path}")
        print("请确保CSV文件存在，或修改脚本中的文件路径")
        return
    
    # 设置每笔交易投入金额
    investment_per_trade = 1.0  # 1元
    
    # 计算交易盈亏
    df = calculate_trade_profit(default_csv_path, investment_per_trade)
    
    if df is not None:
        # 生成分析报告
        total_profit, total_return_rate = generate_profit_analysis(df, investment_per_trade)
        
        # 导出结果
        output_path = export_results(df, default_csv_path)
        
        print("=" * 80)
        print("处理完成!")
        print(f"最终结果: 总收益 {total_profit:.6f} 元，总收益率 {total_return_rate:.4f}%")
        if output_path:
            print(f"详细结果已保存至: {output_path}")
        print("=" * 80)

if __name__ == "__main__":
    main()
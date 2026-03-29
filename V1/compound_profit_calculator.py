#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
复利投资盈亏计算器
每笔交易投入全部现有资金，计算复利投资的最终收益情况
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

def calculate_compound_profit(csv_path, initial_capital=1000.0):
    """
    计算复利投资的盈亏情况
    
    参数:
    csv_path: CSV文件路径
    initial_capital: 初始资金（默认1000元）
    
    返回:
    DataFrame: 包含复利投资计算结果的数据框
    """
    
    print("=" * 80)
    print(f"复利投资盈亏计算器")
    print("=" * 80)
    print(f"文件路径: {csv_path}")
    print(f"初始资金: {initial_capital:.2f} 元")
    print(f"投资模式: 每笔交易投入全部现有资金")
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
    required_columns = ['entry_reason', 'entry_price', 'leave_price', 'entry_time']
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
    
    # 转换时间列并排序
    df['entry_time'] = pd.to_datetime(df['entry_time'])
    df = df.sort_values('entry_time').reset_index(drop=True)
    
    # 检查是否有无效数据
    invalid_rows = df[df['entry_price'].isna() | df['leave_price'].isna() | 
                     (df['entry_price'] <= 0) | (df['leave_price'] <= 0)]
    
    if len(invalid_rows) > 0:
        print(f"⚠ 警告：发现 {len(invalid_rows)} 条无效数据，将被跳过")
        df = df.dropna(subset=['entry_price', 'leave_price'])
        df = df[(df['entry_price'] > 0) & (df['leave_price'] > 0)]
    
    print(f"✓ 有效交易记录: {len(df)} 条")
    print(f"✓ 交易时间范围: {df['entry_time'].min()} 至 {df['entry_time'].max()}")
    print()
    
    # 计算复利投资收益
    print("计算复利投资收益...")
    
    # 初始化计算列
    df['return_rate'] = 0.0  # 收益率
    df['capital_before'] = 0.0  # 交易前资金
    df['capital_after'] = 0.0  # 交易后资金
    df['absolute_profit'] = 0.0  # 绝对盈亏
    df['trade_result'] = ''  # 交易结果
    
    current_capital = initial_capital
    
    for i in range(len(df)):
        # 记录交易前资金
        df.loc[i, 'capital_before'] = current_capital
        
        # 计算收益率
        if df.loc[i, 'entry_reason'] == 'long':
            # 做多收益率 = (出场价格 - 入场价格) / 入场价格
            return_rate = (df.loc[i, 'leave_price'] - df.loc[i, 'entry_price']) / df.loc[i, 'entry_price']
        else:  # short
            # 做空收益率 = (入场价格 - 出场价格) / 入场价格
            return_rate = (df.loc[i, 'entry_price'] - df.loc[i, 'leave_price']) / df.loc[i, 'entry_price']
        
        df.loc[i, 'return_rate'] = return_rate
        
        # 计算交易后资金
        new_capital = current_capital * (1 + return_rate)
        df.loc[i, 'capital_after'] = new_capital
        
        # 计算绝对盈亏
        absolute_profit = new_capital - current_capital
        df.loc[i, 'absolute_profit'] = absolute_profit
        
        # 标记交易结果
        if absolute_profit > 0:
            df.loc[i, 'trade_result'] = '盈利'
        elif absolute_profit < 0:
            df.loc[i, 'trade_result'] = '亏损'
        else:
            df.loc[i, 'trade_result'] = '平手'
        
        # 更新当前资金
        current_capital = new_capital
        
        # 如果资金归零或接近归零，停止计算
        if current_capital <= 0.01:
            print(f"⚠ 警告：第 {i+1} 笔交易后资金接近归零 ({current_capital:.6f} 元)，停止后续交易")
            df = df.iloc[:i+1]  # 只保留到当前交易的数据
            break
    
    print("✓ 复利投资收益计算完成")
    print()
    
    return df

def generate_compound_analysis(df, initial_capital=1000.0):
    """
    生成复利投资分析报告
    
    参数:
    df: 包含复利投资计算结果的数据框
    initial_capital: 初始资金
    """
    
    print("=" * 50)
    print("复利投资分析报告")
    print("=" * 50)
    
    if len(df) == 0:
        print("无有效交易数据")
        return
    
    # 基本统计
    total_trades = len(df)
    profit_trades = len(df[df['absolute_profit'] > 0])
    loss_trades = len(df[df['absolute_profit'] < 0])
    breakeven_trades = len(df[df['absolute_profit'] == 0])
    final_capital = df['capital_after'].iloc[-1]
    
    print(f"1. 交易概况:")
    print(f"   初始资金: {initial_capital:.2f} 元")
    print(f"   最终资金: {final_capital:.2f} 元")
    print(f"   总交易数: {total_trades}")
    print(f"   盈利交易: {profit_trades} ({profit_trades/total_trades*100:.1f}%)")
    print(f"   亏损交易: {loss_trades} ({loss_trades/total_trades*100:.1f}%)")
    print(f"   平手交易: {breakeven_trades} ({breakeven_trades/total_trades*100:.1f}%)")
    print(f"   胜率: {profit_trades/total_trades*100:.2f}%")
    print()
    
    # 总收益分析
    total_profit = final_capital - initial_capital
    total_return_rate = (final_capital / initial_capital - 1) * 100
    
    # 计算年化收益率
    start_date = df['entry_time'].min()
    end_date = df['entry_time'].max()
    days_span = (end_date - start_date).days
    years_span = days_span / 365.25
    
    if years_span > 0:
        annual_return_rate = ((final_capital / initial_capital) ** (1 / years_span) - 1) * 100
    else:
        annual_return_rate = 0
    
    print(f"2. 总收益分析:")
    print(f"   绝对收益: {total_profit:.2f} 元")
    print(f"   总收益率: {total_return_rate:.2f}%")
    print(f"   交易时间跨度: {days_span} 天 ({years_span:.2f} 年)")
    print(f"   年化收益率: {annual_return_rate:.2f}%")
    print()
    
    # 风险分析
    max_capital = df['capital_after'].max()
    min_capital = df['capital_after'].min()
    max_drawdown_from_peak = 0
    peak_capital = initial_capital
    
    # 计算最大回撤
    for capital in df['capital_after']:
        if capital > peak_capital:
            peak_capital = capital
        else:
            drawdown = (peak_capital - capital) / peak_capital
            max_drawdown_from_peak = max(max_drawdown_from_peak, drawdown)
    
    print(f"3. 风险分析:")
    print(f"   资金峰值: {max_capital:.2f} 元")
    print(f"   资金最低点: {min_capital:.2f} 元")
    print(f"   最大回撤: {max_drawdown_from_peak*100:.2f}%")
    print(f"   资金波动范围: {min_capital:.2f} - {max_capital:.2f} 元")
    print()
    
    # 单笔交易分析
    max_single_profit = df['absolute_profit'].max()
    max_single_loss = df['absolute_profit'].min()
    avg_profit = df['absolute_profit'].mean()
    
    print(f"4. 单笔交易分析:")
    print(f"   平均每笔收益: {avg_profit:.2f} 元")
    print(f"   最大单笔盈利: {max_single_profit:.2f} 元")
    print(f"   最大单笔亏损: {max_single_loss:.2f} 元")
    print(f"   盈亏比: {abs(max_single_profit/max_single_loss):.2f}" if max_single_loss != 0 else "   盈亏比: 无限大")
    print()
    
    # 分别统计做多和做空
    long_trades = df[df['entry_reason'] == 'long']
    short_trades = df[df['entry_reason'] == 'short']
    
    print(f"5. 按交易方向分析:")
    if len(long_trades) > 0:
        long_total_profit = long_trades['absolute_profit'].sum()
        long_win_rate = len(long_trades[long_trades['absolute_profit'] > 0]) / len(long_trades) * 100
        print(f"   做多交易:")
        print(f"     交易数: {len(long_trades)}")
        print(f"     总盈亏: {long_total_profit:.2f} 元")
        print(f"     胜率: {long_win_rate:.2f}%")
        print(f"     平均收益: {long_trades['absolute_profit'].mean():.2f} 元")
        print(f"     平均收益率: {long_trades['return_rate'].mean()*100:.4f}%")
    
    if len(short_trades) > 0:
        short_total_profit = short_trades['absolute_profit'].sum()
        short_win_rate = len(short_trades[short_trades['absolute_profit'] > 0]) / len(short_trades) * 100
        print(f"   做空交易:")
        print(f"     交易数: {len(short_trades)}")
        print(f"     总盈亏: {short_total_profit:.2f} 元")
        print(f"     胜率: {short_win_rate:.2f}%")
        print(f"     平均收益: {short_trades['absolute_profit'].mean():.2f} 元")
        print(f"     平均收益率: {short_trades['return_rate'].mean()*100:.4f}%")
    print()
    
    # 收益率分布
    print(f"6. 收益率分布:")
    profit_ranges = [
        (-float('inf'), -0.10, '巨额亏损(< -10%)'),
        (-0.10, -0.05, '大幅亏损(-10% ~ -5%)'),
        (-0.05, -0.01, '小幅亏损(-5% ~ -1%)'),
        (-0.01, 0, '微亏(-1% ~ 0%)'),
        (0, 0.01, '微盈(0% ~ 1%)'),
        (0.01, 0.05, '小幅盈利(1% ~ 5%)'),
        (0.05, 0.10, '大幅盈利(5% ~ 10%)'),
        (0.10, float('inf'), '巨额盈利(> 10%)')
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
    return final_capital, total_return_rate, annual_return_rate

def compare_with_fixed_investment(df, initial_capital=1000.0):
    """
    与固定投资模式进行对比分析
    
    参数:
    df: 包含复利投资计算结果的数据框
    initial_capital: 初始资金
    """
    
    print("=" * 50)
    print("投资策略对比分析")
    print("=" * 50)
    
    if len(df) == 0:
        print("无有效交易数据")
        return
    
    # 复利投资结果
    compound_final = df['capital_after'].iloc[-1]
    compound_profit = compound_final - initial_capital
    compound_return = (compound_final / initial_capital - 1) * 100
    
    # 模拟固定投资结果（每笔交易投入1元）
    total_trades = len(df)
    fixed_investment_per_trade = 1.0
    total_fixed_investment = total_trades * fixed_investment_per_trade
    
    # 计算固定投资的总收益
    fixed_total_profit = df['return_rate'].sum() * fixed_investment_per_trade
    fixed_final = total_fixed_investment + fixed_total_profit
    fixed_return = (fixed_total_profit / total_fixed_investment) * 100
    
    print(f"1. 投资模式对比:")
    print(f"   复利投资模式:")
    print(f"     初始资金: {initial_capital:.2f} 元")
    print(f"     最终资金: {compound_final:.2f} 元")
    print(f"     绝对收益: {compound_profit:.2f} 元")
    print(f"     收益率: {compound_return:.2f}%")
    print()
    print(f"   固定投资模式 (每笔1元):")
    print(f"     总投入: {total_fixed_investment:.2f} 元")
    print(f"     最终价值: {fixed_final:.6f} 元")
    print(f"     绝对收益: {fixed_total_profit:.6f} 元")
    print(f"     收益率: {fixed_return:.4f}%")
    print()
    
    # 效果对比
    if compound_final > initial_capital and fixed_final > total_fixed_investment:
        print(f"2. 效果对比:")
        print(f"   两种策略都实现了盈利")
        print(f"   复利投资效果更佳") if compound_return > fixed_return else print(f"   固定投资效果更佳")
    elif compound_final > initial_capital:
        print(f"2. 效果对比:")
        print(f"   复利投资盈利，固定投资亏损")
        print(f"   复利投资效果明显更佳")
    elif fixed_final > total_fixed_investment:
        print(f"2. 效果对比:")
        print(f"   固定投资盈利，复利投资亏损")
        print(f"   固定投资效果明显更佳")
    else:
        print(f"2. 效果对比:")
        print(f"   两种策略都出现亏损")
        loss_ratio_compound = abs(compound_profit / initial_capital)
        loss_ratio_fixed = abs(fixed_total_profit / total_fixed_investment)
        print(f"   复利投资亏损更小") if loss_ratio_compound < loss_ratio_fixed else print(f"   固定投资亏损更小")
    
    print()
    
    # 风险分析
    compound_volatility = df['return_rate'].std()
    max_drawdown = 0
    peak = initial_capital
    
    for capital in df['capital_after']:
        if capital > peak:
            peak = capital
        drawdown = (peak - capital) / peak
        max_drawdown = max(max_drawdown, drawdown)
    
    print(f"3. 风险分析:")
    print(f"   复利投资最大回撤: {max_drawdown*100:.2f}%")
    print(f"   收益率波动性: {compound_volatility*100:.4f}%")
    print(f"   风险收益比: {compound_return/max_drawdown/100:.2f}" if max_drawdown > 0 else "   风险收益比: 无限大")
    print()

def export_compound_results(df, csv_path, initial_capital, output_suffix="_compound_investment"):
    """
    导出复利投资结果到新的CSV文件
    
    参数:
    df: 包含复利投资计算结果的数据框
    csv_path: 原CSV文件路径
    initial_capital: 初始资金
    output_suffix: 输出文件后缀
    """
    
    # 生成输出文件路径
    base_path = os.path.splitext(csv_path)[0]
    output_path = f"{base_path}{output_suffix}.csv"
    
    # 选择要输出的列
    output_columns = list(df.columns)
    
    # 添加摘要信息到第一行
    summary_row = pd.DataFrame({
        'WINDOW_B': [f"初始资金: {initial_capital}"],
        'WINDOW_S': [f"最终资金: {df['capital_after'].iloc[-1]:.2f}"],
        'CRIT': [f"总收益: {df['capital_after'].iloc[-1] - initial_capital:.2f}"],
        'entry_time': [f"收益率: {(df['capital_after'].iloc[-1]/initial_capital-1)*100:.2f}%"],
        'entry_reason': ['复利投资模式'],
        **{col: [''] for col in df.columns if col not in ['WINDOW_B', 'WINDOW_S', 'CRIT', 'entry_time', 'entry_reason']}
    })
    
    # 合并摘要行和数据
    final_df = pd.concat([summary_row, df], ignore_index=True)
    
    # 导出到CSV
    try:
        final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"✓ 复利投资结果已导出到: {output_path}")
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
    
    # 设置初始资金
    initial_capital = 1000.0  # 1000元初始资金
    
    # 计算复利投资盈亏
    df = calculate_compound_profit(default_csv_path, initial_capital)
    
    if df is not None and len(df) > 0:
        # 生成复利投资分析报告
        final_capital, total_return_rate, annual_return_rate = generate_compound_analysis(df, initial_capital)
        
        # 对比分析
        compare_with_fixed_investment(df, initial_capital)
        
        # 导出结果
        output_path = export_compound_results(df, default_csv_path, initial_capital)
        
        print("=" * 80)
        print("复利投资计算完成!")
        print(f"初始资金: {initial_capital:.2f} 元")
        print(f"最终资金: {final_capital:.2f} 元")
        print(f"总收益: {final_capital - initial_capital:.2f} 元")
        print(f"总收益率: {total_return_rate:.2f}%")
        print(f"年化收益率: {annual_return_rate:.2f}%")
        if output_path:
            print(f"详细结果已保存至: {output_path}")
        print("=" * 80)

if __name__ == "__main__":
    main()
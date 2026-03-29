#!/usr/bin/env python3
"""
Post-Transaction Analysis Tool
分析交易数据，计算每笔交易的盈亏，并按盈亏金额排序

假设条件：每次交易固定投入1元
计算逻辑：
- 做空(short): 价格下跌时盈利，P&L = -price_change_ratio * 投入金额
- 做多(long): 价格上涨时盈利，P&L = price_change_ratio * 投入金额
"""

import pandas as pd
import os
from datetime import datetime


def load_transaction_data(file_path):
    """
    加载交易数据CSV文件
    
    Args:
        file_path (str): CSV文件路径
    
    Returns:
        pd.DataFrame: 交易数据
    """
    try:
        df = pd.read_csv(file_path)
        print(f"成功加载 {len(df)} 条交易记录")
        return df
    except FileNotFoundError:
        print(f"错误：找不到文件 {file_path}")
        return None
    except Exception as e:
        print(f"加载文件时出错: {e}")
        return None


def calculate_pnl(df, investment_amount=1.0):
    """
    计算每笔交易的盈亏金额
    
    Args:
        df (pd.DataFrame): 交易数据
        investment_amount (float): 每次交易投入金额，默认1元
    
    Returns:
        pd.DataFrame: 包含盈亏计算的数据
    """
    # 复制数据框避免修改原数据
    result_df = df.copy()
    
    # 计算盈亏金额
    # 做空(short): 价格下跌为正收益，所以用负号
    # 做多(long): 价格上涨为正收益，直接使用price_change_ratio
    result_df['pnl_amount'] = result_df.apply(
        lambda row: (-row['price_change_ratio'] * investment_amount 
                    if row['entry_reason'] == 'short' 
                    else row['price_change_ratio'] * investment_amount), 
        axis=1
    )
    
    # 四舍五入到4位小数
    result_df['pnl_amount'] = result_df['pnl_amount'].round(4)
    
    return result_df


def analyze_and_sort_transactions(df):
    """
    分析交易数据并按盈亏金额排序
    
    Args:
        df (pd.DataFrame): 包含盈亏计算的交易数据
    
    Returns:
        pd.DataFrame: 按盈亏金额降序排列的数据
    """
    # 按盈亏金额降序排列（盈利最多的在前）
    sorted_df = df.sort_values('pnl_amount', ascending=False).reset_index(drop=True)
    
    # 计算统计信息
    total_pnl = sorted_df['pnl_amount'].sum()
    profitable_trades = len(sorted_df[sorted_df['pnl_amount'] > 0])
    total_trades = len(sorted_df)
    win_rate = (profitable_trades / total_trades) * 100 if total_trades > 0 else 0
    
    best_trade = sorted_df['pnl_amount'].max()
    worst_trade = sorted_df['pnl_amount'].min()
    
    print(f"\n=== 交易分析统计 ===")
    print(f"总交易数: {total_trades}")
    print(f"盈利交易数: {profitable_trades}")
    print(f"胜率: {win_rate:.2f}%")
    print(f"总盈亏: {total_pnl:.4f} 元")
    print(f"最佳交易: {best_trade:.4f} 元")
    print(f"最差交易: {worst_trade:.4f} 元")
    
    return sorted_df


def save_analysis_results(df, original_file_path):
    """
    保存分析结果到新的CSV文件
    
    Args:
        df (pd.DataFrame): 分析后的数据
        original_file_path (str): 原始文件路径
    """
    # 生成输出文件名
    dir_path = os.path.dirname(original_file_path)
    original_name = os.path.basename(original_file_path)
    name_without_ext = os.path.splitext(original_name)[0]
    output_file = os.path.join(dir_path, f"{name_without_ext}_analysis.csv")
    
    try:
        # 保存到CSV文件
        df.to_csv(output_file, index=False)
        print(f"\n分析结果已保存到: {output_file}")
        return output_file
    except Exception as e:
        print(f"保存文件时出错: {e}")
        return None


def main():
    """
    主函数：执行完整的交易分析流程
    """
    # 输入文件路径
    input_file = "transactions_price/BTCUSDT_B20160_S1440_C1.0_optimized.csv"
    
    print("=== 交易后分析工具 ===")
    print(f"分析文件: {input_file}")
    
    # 1. 加载数据
    df = load_transaction_data(input_file)
    if df is None:
        return
    
    print(f"数据列: {list(df.columns)}")
    
    # 2. 计算盈亏
    df_with_pnl = calculate_pnl(df, investment_amount=1.0)
    
    # 3. 分析和排序
    sorted_df = analyze_and_sort_transactions(df_with_pnl)
    
    # 4. 保存结果
    output_file = save_analysis_results(sorted_df, input_file)
    
    if output_file:
        print(f"\n前5名最盈利的交易:")
        print(sorted_df[['entry_time', 'entry_reason', 'price_change_ratio', 'pnl_amount']].head())
        
        print(f"\n前5名最亏损的交易:")
        print(sorted_df[['entry_time', 'entry_reason', 'price_change_ratio', 'pnl_amount']].tail())


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OPTIMIZED Stop Hunt Strategy V1 - Backtesting Program (15-Candle Average Version)
优化版 Stop Hunt策略V1 - 回测程序（15根K线平均值版本）

🏗️ SYSTEM ARCHITECTURE OVERVIEW 🏗️
系统架构概述

This backtesting system consists of four integrated modules:
此回测系统由四个集成模块组成：

1. backtest_price_15m_price.py (THIS FILE) - Backtesting engine
   - Loads data and runs parameter combinations
   - Controls the main backtest loop and trade execution
   - Generates performance reports and CSV files
   
2. optimized_calculations_15m.py - ACTIVE strategy implementation  
   - Contains the ACTUAL strategy logic used by backtest
   - Pre-computes rolling statistics for O(n) performance
   - ⚠️ THIS is where strategy modifications should be made
   
3. strategy_price_15m.py - Reference/documentation
   - Contains strategy documentation and reference implementation
   - NOT used by backtest - for development/real-time trading only
   - ⚠️ Changes here do NOT affect backtest results
   
4. strategy_price_15m_params.py - Parameter configuration
   - Defines all valid parameter combinations for testing
   - Recently corrected to use short-term parameters (5m-14d)
   
5. indicators.py - Unified technical indicators
   - Single source of truth for all indicator calculations
   - Eliminates code duplication across modules

Key Features:
主要特性:
1. Uses 15-candle average instead of single candle for current values - 使用15根K线平均值替代单根K线的当前值
2. Pre-computed rolling statistics - 预计算滚动统计量
3. Vectorized operations using numpy - 使用numpy向量化操作  
4. Eliminated O(n²) complexity - 消除O(n²)复杂度
5. Reduced DataFrame operations - 减少DataFrame操作
6. Optimized progress reporting - 优化进度报告
7. Smoother signals with reduced noise - 更平滑的信号，减少噪声

Expected Performance Gain: 50-90% faster execution
预期性能提升: 执行速度提升50-90%

Author: Stop Hunt Strategy System - Performance Optimized (15-Candle Average)
Date: 2025-01-30
Last Updated: 2025-01-31 (System architecture documentation added)
"""

import pandas as pd
import numpy as np
import os
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Import optimized calculations module (15-candle average version)
from optimized_calculations_15m import OptimizedCalculations

# Import parameter configuration module
from strategy_price_15m_params import (
    validate_params,
    get_time_description,
    WINDOW_B_OPTIONS,
    WINDOW_S_OPTIONS,
    CRIT_OPTIONS
)

# =============================================================================
# 配置常量 (Configuration Constants)
# =============================================================================

# 数据文件路径
DATA_FILE_PATH = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V0/dataset/BTCUSDT_SPOT.h5'

# 输出目录 (15-candle average version)
TRANSACTIONS_DIR = 'transactions_price_15avg'
PERFORMANCE_FILE = 'performance_summary_price_15avg.txt'

# 回测时间范围（可选配置）
BACKTEST_START_DATE = '2025-01-01'   #  回测开始日期设置为2023年1月1日
BACKTEST_END_DATE = None    # None表示使用全部数据

# =============================================================================
# 数据加载函数 (Data Loading Functions)
# =============================================================================

def load_data(file_path: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """
    加载1分钟频率的BTCUSDT数据
    Load 1-minute frequency BTCUSDT data
    """
    print(f"加载数据文件: {file_path}")
    
    # 读取h5文件
    df = pd.read_hdf(file_path)
    
    # 确保索引是datetime类型
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'open_time' in df.columns:
            df = df.set_index('open_time')
        df.index = pd.to_datetime(df.index)
    
    # 过滤时间范围
    if start_date:
        df = df[df.index >= start_date]
    if end_date:
        df = df[df.index <= end_date]
    
    # 验证必需的列
    required_columns = ['open', 'high', 'low', 'close', 'volume', 'taker_buy_volume']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"数据缺少必需的列: {missing_columns}")
    
    print(f"数据加载完成: {len(df)} 条记录")
    print(f"时间范围: {df.index[0]} 到 {df.index[-1]}")
    
    return df

# =============================================================================
# 参数组合生成器 (Parameter Combination Generator)  
# =============================================================================

def generate_parameter_combinations() -> List[Dict]:
    """
    生成所有有效的参数组合
    Generate all valid parameter combinations
    """
    combinations = []
    
    # 生成所有组合
    for window_B in WINDOW_B_OPTIONS:
        for window_S in WINDOW_S_OPTIONS:
            for crit in CRIT_OPTIONS:
                params = {
                    'window_B': window_B,
                    'window_S': window_S,
                    'crit': crit
                }
                
                # 验证参数有效性
                is_valid, errors = validate_params(params)
                if is_valid:
                    combinations.append(params)
                else:
                    print(f"跳过无效参数组合: {params}, 错误: {errors}")
    
    print(f"生成了 {len(combinations)} 个有效参数组合")
    return combinations

# =============================================================================
# 优化的进度显示函数 (Optimized Progress Display Functions)
# =============================================================================

class OptimizedProgressBar:
    """
    优化的进度条类，减少字符串操作开销
    Optimized progress bar class to reduce string operation overhead
    """
    
    def __init__(self, total_steps: int, bar_width: int = 20, update_interval: int = 1000):
        self.total_steps = total_steps
        self.bar_width = bar_width
        self.update_interval = update_interval
        self.last_update = 0
        self.start_time = time.time()
        
    def update(self, current_step: int, trade_count: int = 0, successful_trades: int = 0):
        """
        更新进度条 (仅在达到更新间隔时)
        Update progress bar (only when update interval is reached)
        """
        if current_step - self.last_update < self.update_interval and current_step < self.total_steps:
            return
            
        self.last_update = current_step
        progress = current_step / self.total_steps if self.total_steps > 0 else 0
        
        # 创建进度条
        filled_chars = int(self.bar_width * progress)
        bar = '█' * filled_chars + '░' * (self.bar_width - filled_chars)
        
        # 计算成功率和剩余时间
        success_rate = (successful_trades / trade_count * 100) if trade_count > 0 else 0
        elapsed_time = time.time() - self.start_time
        eta = (elapsed_time / progress * (1 - progress)) if progress > 0 else 0
        
        # 格式化输出
        progress_str = f"\r[{bar}] {progress*100:5.1f}% | 交易: {trade_count} | 成功: {successful_trades} ({success_rate:.1f}%) | ETA: {eta:.0f}s"
        
        # 打印进度条
        print(progress_str, end='', flush=True)
        
    def finish(self):
        """完成进度条显示"""
        print()  # 换行

# =============================================================================
# 交易记录器 (Trade Recorder)
# =============================================================================

class TradeRecorder:
    """交易记录器类 - 优化版本使用list预分配"""
    
    def __init__(self, estimated_trades: int = 10000):
        # 预分配列表以减少内存重新分配
        self.trades = []
        self.trades.reserve(estimated_trades) if hasattr(list, 'reserve') else None
        
    def add_trade(self, trade_info: Dict):
        """添加交易记录"""
        self.trades.append(trade_info)
        
    def get_trades_df(self) -> pd.DataFrame:
        """获取交易记录DataFrame"""
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame(self.trades)
    
    def save_to_csv(self, file_path: str):
        """保存交易记录到CSV文件"""
        df = self.get_trades_df()
        if not df.empty:
            df.to_csv(file_path, index=False, encoding='utf-8')
            print(f"保存 {len(df)} 笔交易记录到: {file_path}")
        else:
            print(f"无交易记录需要保存")

# =============================================================================
# 优化的回测引擎 (Optimized Backtesting Engine)
# =============================================================================

def backtest_single_combination_optimized(df: pd.DataFrame, params: Dict, show_details: bool = True) -> Tuple[TradeRecorder, Dict]:
    """
    优化版本的单个参数组合回测
    Optimized version of single parameter combination backtesting
    
    Major optimizations:
    1. Pre-compute all rolling statistics once
    2. Use numpy arrays for fast data access  
    3. Eliminate DataFrame slicing in loops
    4. Reduce progress bar update frequency
    """
    print(f"初始化优化计算模块...")
    start_time = time.time()
    
    # 初始化优化计算模块 (一次性预计算所有统计量)
    calc = OptimizedCalculations(df, params)
    
    init_time = time.time() - start_time
    print(f"预计算完成，耗时: {init_time:.2f}秒")
    
    recorder = TradeRecorder()
    
    # 检查数据充足性
    min_bars_needed = calc.get_minimum_data_requirement()
    if len(df) < min_bars_needed:
        print(f"数据不足: 需要至少 {min_bars_needed} 条记录")
        return recorder, {'total_trades': 0, 'successful_trades': 0, 'score': 0, 'success_ratio': 0}
    
    # 初始化状态变量
    position = None  # None, 'long', 'short'
    entry_time_idx = None
    entry_price = None
    entry_details = None
    
    # 信号延迟执行机制 - 新增待执行信号缓存
    pending_entry_signal = None  # 待执行入场信号
    pending_exit_signal = None   # 待执行出场信号
    
    # 获取时间范围和索引
    data_length = len(df)
    time_index = df.index
    
    # 初始化进度条
    total_steps = data_length - min_bars_needed
    progress_bar = OptimizedProgressBar(total_steps, update_interval=max(500, total_steps // 200))
    
    # 交易统计变量
    trade_count = 0
    successful_trades = 0
    
    # 资金管理 - 初始100元，每次投入1元
    initial_capital = 100.0
    current_capital = initial_capital
    min_capital = initial_capital
    max_capital = initial_capital
    
    # 多空分别统计
    long_trades = 0
    long_wins = 0
    long_profit = 0.0
    short_trades = 0
    short_wins = 0
    short_profit = 0.0
    
    # 主回测循环 - 优化版本
    print(f"开始优化回测循环...")
    backtest_start = time.time()
    
    for i in range(min_bars_needed, data_length):
        current_time = time_index[i]
        
        # 更新进度条
        progress_bar.update(i - min_bars_needed, trade_count, successful_trades)
        
        # ========== 第一步：执行上一根K线产生的待执行信号 ==========
        # 执行待处理的入场信号
        if position is None and pending_entry_signal is not None:
            # 使用当前K线的收盘价作为实际入场价格
            actual_entry_price = df.iloc[i]['close']
            
            position = pending_entry_signal['position']
            entry_time_idx = i  # 实际入场时间是当前K线
            entry_price = actual_entry_price
            entry_details = pending_entry_signal['details']
            # 更新entry_details中的价格为实际入场价格
            entry_details['actual_entry_price'] = actual_entry_price
            
            trade_count += 1
            if position == 'long':
                long_trades += 1
            else:
                short_trades += 1
            
            # 清除已执行的信号
            pending_entry_signal = None
        
        # 执行待处理的出场信号
        elif position is not None and pending_exit_signal is not None:
            # 使用当前K线的收盘价作为实际出场价格
            actual_leave_price = df.iloc[i]['close']
            leave_time = current_time
            leave_price = actual_leave_price
            
            # 处理多头出场
            if position == 'long':
                # 计算盈亏
                investment_amount = 1.0
                profit_pct = (leave_price - entry_price) / entry_price
                trade_profit = investment_amount * profit_pct
                is_successful = leave_price > entry_price
                long_profit += trade_profit
                if is_successful:
                    long_wins += 1
                    successful_trades += 1
                
                # 更新资金状态
                current_capital += trade_profit
                min_capital = min(min_capital, current_capital)
                max_capital = max(max_capital, current_capital)
                
                # 记录交易
                price_change_ratio = (leave_price - entry_price) / entry_price
                con1_price_change_ratio = -entry_details.get('price_decline_ratio', 0)
                pnl_amount = 1.0 * price_change_ratio
                
                trade_info = {
                    'WINDOW_B': params['window_B'],
                    'WINDOW_S': params['window_S'],
                    'CRIT': params['crit'],
                    'entry_time': time_index[entry_time_idx],
                    'entry_reason': 'long',
                    'entry_price': entry_price,
                    'leave_time': leave_time,
                    'leave_price': leave_price,
                    'price_change_ratio': price_change_ratio,
                    'pnl_amount': pnl_amount,
                    'con1_price_change_ratio': con1_price_change_ratio,
                    'taker_buy_volume': entry_details.get('current_taker_buy_volume', 0),
                    'taker_buy_ratio': entry_details.get('current_taker_buy_ratio', 0),
                    'bias_ma': entry_details.get('bias_ma', 0),
                    'bias_std': entry_details.get('bias_std', 0)
                }
                recorder.add_trade(trade_info)
                
            # 处理空头出场
            else:  # position == 'short'
                # 计算盈亏
                investment_amount = 1.0
                profit_pct = (entry_price - leave_price) / entry_price
                trade_profit = investment_amount * profit_pct
                is_successful = leave_price < entry_price
                short_profit += trade_profit
                if is_successful:
                    short_wins += 1
                    successful_trades += 1
                
                # 更新资金状态
                current_capital += trade_profit
                min_capital = min(min_capital, current_capital)
                max_capital = max(max_capital, current_capital)
                
                # 记录交易
                price_change_ratio = (leave_price - entry_price) / entry_price
                con1_price_change_ratio = entry_details.get('price_rise_ratio', 0)
                pnl_amount = 1.0 * (-price_change_ratio)
                
                trade_info = {
                    'WINDOW_B': params['window_B'],
                    'WINDOW_S': params['window_S'],
                    'CRIT': params['crit'],
                    'entry_time': time_index[entry_time_idx],
                    'entry_reason': 'short',
                    'entry_price': entry_price,
                    'leave_time': leave_time,
                    'leave_price': leave_price,
                    'price_change_ratio': price_change_ratio,
                    'pnl_amount': pnl_amount,
                    'con1_price_change_ratio': con1_price_change_ratio,
                    'taker_buy_volume': entry_details.get('current_taker_buy_volume', 0),
                    'taker_buy_ratio': entry_details.get('current_taker_buy_ratio', 0),
                    'bias_ma': entry_details.get('bias_ma', 0),
                    'bias_std': entry_details.get('bias_std', 0)
                }
                recorder.add_trade(trade_info)
            
            # 重置仓位和清除信号
            position = None
            entry_time_idx = None
            entry_price = None
            entry_details = None
            pending_exit_signal = None
        
        # ========== 第二步：检查当前K线的信号（存入缓存但不执行） ==========
        # 无仓位时检查入场信号 (使用优化计算)
        if position is None and pending_entry_signal is None:
            # 检查多头信号
            long_signal, long_details = calc.get_long_entry_signals(i)
            if long_signal:
                # 存入待执行信号缓存，下一根K线执行
                pending_entry_signal = {
                    'position': 'long',
                    'details': long_details,
                    'signal_idx': i
                }
            else:
                # 检查空头信号
                short_signal, short_details = calc.get_short_entry_signals(i)
                if short_signal:
                    # 存入待执行信号缓存，下一根K线执行
                    pending_entry_signal = {
                        'position': 'short',
                        'details': short_details,
                        'signal_idx': i
                    }
        
        # 有仓位时检查出场信号 (使用优化计算)
        elif position == 'long' and pending_exit_signal is None:
            should_exit, _ = calc.check_long_exit(i)
            if should_exit:
                # 存入待执行出场信号缓存，下一根K线执行
                pending_exit_signal = {
                    'position': 'long',
                    'signal_idx': i
                }
                
        elif position == 'short' and pending_exit_signal is None:
            should_exit, _ = calc.check_short_exit(i)
            if should_exit:
                # 存入待执行出场信号缓存，下一根K线执行
                pending_exit_signal = {
                    'position': 'short',
                    'signal_idx': i
                }
    
    # 完成进度条
    progress_bar.finish()
    
    # 处理未执行的待处理信号（记录警告信息）
    if pending_entry_signal is not None:
        print(f"警告：回测结束时有未执行的入场信号 (位置: {pending_entry_signal['position']}, 信号索引: {pending_entry_signal['signal_idx']})")
    if pending_exit_signal is not None:
        print(f"警告：回测结束时有未执行的出场信号 (位置: {pending_exit_signal['position']}, 信号索引: {pending_exit_signal['signal_idx']})")
    
    backtest_time = time.time() - backtest_start
    print(f"回测循环完成，耗时: {backtest_time:.2f}秒")
    
    # 计算性能统计
    trades_df = recorder.get_trades_df()
    if not trades_df.empty:
        total_trades = len(trades_df)
        total_profit = long_profit + short_profit
        success_ratio = successful_trades / total_trades if total_trades > 0 else 0
        
        # 多头统计
        long_win_rate = long_wins / long_trades if long_trades > 0 else 0
        
        # 空头统计  
        short_win_rate = short_wins / short_trades if short_trades > 0 else 0
        
        performance = {
            'total_trades': total_trades,
            'successful_trades': successful_trades,
            'total_profit': total_profit,
            'success_ratio': success_ratio,
            'min_capital': min_capital,
            'max_capital': max_capital,
            'long_trades': long_trades,
            'long_wins': long_wins,
            'long_win_rate': long_win_rate,
            'long_profit': long_profit,
            'short_trades': short_trades,
            'short_wins': short_wins,
            'short_win_rate': short_win_rate,
            'short_profit': short_profit,
            'init_time': init_time,
            'backtest_time': backtest_time,
            'total_time': init_time + backtest_time
        }
    else:
        performance = {
            'total_trades': 0,
            'successful_trades': 0,
            'total_profit': 0.0,
            'success_ratio': 0,
            'min_capital': initial_capital,
            'max_capital': initial_capital,
            'long_trades': 0,
            'long_wins': 0,
            'long_win_rate': 0,
            'long_profit': 0.0,
            'short_trades': 0,
            'short_wins': 0,
            'short_win_rate': 0,
            'short_profit': 0.0,
            'init_time': init_time,
            'backtest_time': backtest_time,
            'total_time': init_time + backtest_time
        }
    
    return recorder, performance

# =============================================================================
# 主回测函数 (Main Backtesting Function)
# =============================================================================

def run_full_backtest_optimized():
    """运行优化版完整回测"""
    
    print("=" * 80)
    print("Stop Hunt Strategy V1 - 15根K线平均值版本回测程序")
    print("15-CANDLE AVERAGE VERSION - Expected 50-90% Performance Improvement")
    print("使用15根K线平均值替代单根K线，获得更平滑的交易信号")
    print("=" * 80)
    
    # 创建输出目录
    os.makedirs(TRANSACTIONS_DIR, exist_ok=True)
    
    # 加载数据
    print("\n1. 加载数据...")
    df = load_data(DATA_FILE_PATH, BACKTEST_START_DATE, BACKTEST_END_DATE)
    
    # 生成参数组合
    print("\n2. 生成参数组合...")
    combinations = generate_parameter_combinations()
    
    # 运行回测
    print("\n3. 开始优化回测...")
    all_results = []
    total_backtest_start = time.time()
    
    for i, params in enumerate(combinations):
        # 显示当前参数组合
        window_B_desc = get_time_description('window_B', params['window_B'])
        window_S_desc = get_time_description('window_S', params['window_S'])
        print(f"\n{'='*80}")
        print(f"参数组合 [{i+1}/{len(combinations)}]: B={params['window_B']}({window_B_desc}), "
              f"S={params['window_S']}({window_S_desc}), C={params['crit']}")
        print(f"{'='*80}")
        
        try:
            # 运行优化回测
            combination_start = time.time()
            recorder, performance = backtest_single_combination_optimized(df, params, show_details=True)
            combination_time = time.time() - combination_start
            
            # 保存交易记录
            if performance['total_trades'] > 0:
                csv_filename = f"BTCUSDT_B{params['window_B']}_S{params['window_S']}_C{params['crit']}_15avg.csv"
                csv_path = os.path.join(TRANSACTIONS_DIR, csv_filename)
                recorder.save_to_csv(csv_path)
            
            # 记录结果
            result = {
                'params': params,
                'performance': performance,
                'param_str': f"B={params['window_B']}, S={params['window_S']}, C={params['crit']}",
                'total_time': combination_time
            }
            all_results.append(result)
            
            # 显示结果摘要
            print(f"\n{'─'*40}")
            print(f"回测结果摘要:")
            print(f"  总交易数: {performance['total_trades']}")
            print(f"  成功交易: {performance['successful_trades']}")
            print(f"  失败交易: {performance['total_trades'] - performance['successful_trades']}")
            print(f"  总收益: {performance['total_profit']:.4f}元")
            print(f"  成功率: {performance['success_ratio']:.2%}")
            print(f"  最小资金: {performance['min_capital']:.4f}元")
            print(f"  最大资金: {performance['max_capital']:.4f}元")
            print(f"  做多: {performance['long_trades']}次, 胜率{performance['long_win_rate']:.2%}, 收益{performance['long_profit']:.4f}元")
            print(f"  做空: {performance['short_trades']}次, 胜率{performance['short_win_rate']:.2%}, 收益{performance['short_profit']:.4f}元")
            print(f"  执行时间: {combination_time:.2f}秒 (预计算: {performance['init_time']:.2f}s, 回测: {performance['backtest_time']:.2f}s)")
            print(f"{'─'*40}")
            
        except Exception as e:
            print(f"  错误: {str(e)}")
            continue
    
    total_backtest_time = time.time() - total_backtest_start
    
    # 生成性能摘要
    print("\n4. 生成性能摘要...")
    generate_performance_summary_optimized(all_results, total_backtest_time)
    
    print(f"\n优化回测完成! 总耗时: {total_backtest_time:.2f}秒")

# =============================================================================
# 性能摘要生成器 (Performance Summary Generator)
# =============================================================================

def generate_performance_summary_optimized(results: List[Dict], total_time: float):
    """
    生成优化版性能摘要文件
    Generate optimized performance summary file
    """
    # 按总收益排序（从高到低）
    sorted_results = sorted(results, key=lambda x: x['performance']['total_profit'], reverse=True)
    
    # 生成摘要文本
    with open(PERFORMANCE_FILE, 'w', encoding='utf-8') as f:
        f.write("Stop Hunt Strategy V1 - 15根K线平均值版本性能摘要报告\n")
        f.write("15-CANDLE AVERAGE VERSION Performance Summary Report\n")
        f.write("=" * 120 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"测试参数组合数: {len(results)}\n")
        f.write(f"总执行时间: {total_time:.2f}秒\n")
        f.write("=" * 120 + "\n\n")
        
        # 写入表头
        f.write(f"{'排名':<4}{'参数组合':<25}{'总收益':<12}{'交易次数':<8}{'胜率':<8}{'最小资金':<10}{'最大资金':<10}")
        f.write(f"{'做多次数':<8}{'做多胜率':<10}{'做多收益':<12}{'做空次数':<8}{'做空胜率':<10}{'做空收益':<12}{'执行时间':<10}\n")
        f.write("-" * 170 + "\n")
        
        # 写入数据
        for i, result in enumerate(sorted_results, 1):
            params = result['params']
            perf = result['performance']
            exec_time = result.get('total_time', 0)
            
            # 构建参数字符串  
            param_str = f"B{params['window_B']},S{params['window_S']},C{params['crit']}"
            
            # 格式化行
            row = (f"{i:<4}{param_str:<25}{perf['total_profit']:<12.4f}{perf['total_trades']:<8}"
                   f"{perf['success_ratio']:<8.2%}{perf['min_capital']:<10.4f}{perf['max_capital']:<10.4f}"
                   f"{perf['long_trades']:<8}{perf['long_win_rate']:<10.2%}{perf['long_profit']:<12.4f}"
                   f"{perf['short_trades']:<8}{perf['short_win_rate']:<10.2%}{perf['short_profit']:<12.4f}"
                   f"{exec_time:<10.2f}")
            f.write(row + "\n")
        
        # 写入统计信息
        f.write("\n" + "=" * 120 + "\n")
        f.write("统计摘要:\n")
        
        # 计算统计数据
        total_trades_all = sum(r['performance']['total_trades'] for r in results)
        successful_trades_all = sum(r['performance']['successful_trades'] for r in results)
        total_profit_all = sum(r['performance']['total_profit'] for r in results)
        avg_success_ratio = successful_trades_all / total_trades_all if total_trades_all > 0 else 0
        avg_exec_time = sum(r.get('total_time', 0) for r in results) / len(results) if results else 0
        
        # 找出最佳参数
        if sorted_results:
            best_result = sorted_results[0]
            best_params = best_result['params']
            best_perf = best_result['performance']
            
            f.write(f"\n最佳参数组合（按总收益排序）:\n")
            f.write(f"  - WINDOW_B: {best_params['window_B']} ({get_time_description('window_B', best_params['window_B'])})\n")
            f.write(f"  - WINDOW_S: {best_params['window_S']} ({get_time_description('window_S', best_params['window_S'])})\n")
            f.write(f"  - CRIT: {best_params['crit']}\n")
            f.write(f"  - 总收益: {best_perf['total_profit']:.4f}元\n")
            f.write(f"  - 成功率: {best_perf['success_ratio']:.2%}\n")
            f.write(f"  - 执行时间: {best_result.get('total_time', 0):.2f}秒\n")
        
        f.write(f"\n总体统计:\n")
        f.write(f"  - 总交易次数: {total_trades_all}\n")
        f.write(f"  - 总成功次数: {successful_trades_all}\n")
        f.write(f"  - 总收益: {total_profit_all:.4f}元\n")
        f.write(f"  - 平均成功率: {avg_success_ratio:.2%}\n")
        f.write(f"  - 总执行时间: {total_time:.2f}秒\n")
        f.write(f"  - 平均每组合执行时间: {avg_exec_time:.2f}秒\n")
        
        # 有交易的参数组合数
        active_combinations = sum(1 for r in results if r['performance']['total_trades'] > 0)
        f.write(f"  - 有交易的参数组合: {active_combinations}/{len(results)}\n")
        
        # 多空统计
        total_long_trades = sum(r['performance']['long_trades'] for r in results)
        total_short_trades = sum(r['performance']['short_trades'] for r in results)
        total_long_profit = sum(r['performance']['long_profit'] for r in results)
        total_short_profit = sum(r['performance']['short_profit'] for r in results)
        
        f.write(f"  - 总做多次数: {total_long_trades}, 总做多收益: {total_long_profit:.4f}元\n")
        f.write(f"  - 总做空次数: {total_short_trades}, 总做空收益: {total_short_profit:.4f}元\n")
        
        # 性能优化信息
        f.write(f"\n性能优化信息:\n")
        f.write(f"  - 使用预计算滚动统计量\n")
        f.write(f"  - 向量化操作减少计算复杂度\n")
        f.write(f"  - 优化的数据结构和内存使用\n")
        f.write(f"  - 减少DataFrame操作开销\n")
    
    print(f"优化版性能摘要已保存到: {PERFORMANCE_FILE}")

# =============================================================================
# 主程序入口 (Main Program Entry)
# =============================================================================

if __name__ == "__main__":
    run_full_backtest_optimized()
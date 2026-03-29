#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stop Hunt Strategy V1 - Backtesting Program
使用1分钟频率数据回测价格突破策略

功能说明:
1. 使用BTCUSDT 1分钟数据进行回测
2. 测试所有参数组合 (WINDOW_B × WINDOW_S × CRIT)
3. 记录每笔交易的详细信息
4. 生成按积分排序的性能报告

Author: Stop Hunt Strategy System
Date: 2025-01-28
"""

import pandas as pd
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# 导入策略模块
from strategy_price_1m import (
    detect_entry_signals,
    check_exit_conditions
)

# 导入参数配置模块
from strategy_price_1m_params import (
    validate_params,
    get_time_description,
    WINDOW_B_OPTIONS,
    WINDOW_S_OPTIONS,
    CRIT_OPTIONS
)

# =============================================================================
# 配置常量
# =============================================================================

# 数据文件路径
DATA_FILE_PATH = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V0/dataset/BTCUSDT_SPOT.h5'

# 输出目录
TRANSACTIONS_DIR = 'transactions'
PERFORMANCE_FILE = 'performance_summary.txt'

# 回测时间范围（可选配置）
BACKTEST_START_DATE = None  # None表示使用全部数据
BACKTEST_END_DATE = None    # None表示使用全部数据

# =============================================================================
# 数据加载函数
# =============================================================================

def load_data(file_path: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
    """
    加载1分钟频率的BTCUSDT数据
    
    Args:
        file_path: h5文件路径
        start_date: 开始日期 (YYYY-MM-DD格式)
        end_date: 结束日期 (YYYY-MM-DD格式)
        
    Returns:
        pd.DataFrame: 加载的数据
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
# 参数组合生成器
# =============================================================================

def generate_parameter_combinations() -> List[Dict]:
    """
    生成所有有效的参数组合
    
    Returns:
        List[Dict]: 参数组合列表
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
# 进度条显示函数
# =============================================================================

def display_progress_bar(current_time, start_time, end_time, trade_count, successful_trades, bar_width=20):
    """
    显示进度条
    
    Args:
        current_time: 当前处理的时间
        start_time: 数据开始时间
        end_time: 数据结束时间
        trade_count: 总交易数
        successful_trades: 成功交易数
        bar_width: 进度条宽度（字符数）
    """
    # 计算时间进度
    total_duration = (end_time - start_time).total_seconds()
    elapsed_duration = (current_time - start_time).total_seconds()
    progress = elapsed_duration / total_duration if total_duration > 0 else 0
    
    # 创建进度条
    filled_chars = int(bar_width * progress)
    bar = '█' * filled_chars + '░' * (bar_width - filled_chars)
    
    # 计算成功率
    success_rate = (successful_trades / trade_count * 100) if trade_count > 0 else 0
    
    # 格式化输出
    time_str = current_time.strftime('%Y-%m-%d %H:%M')
    progress_str = f"\r[{time_str}] [{bar}] {progress*100:5.1f}% | 交易: {trade_count} | 成功: {successful_trades} ({success_rate:.1f}%)"
    
    # 打印进度条（使用\r覆盖同一行）
    print(progress_str, end='', flush=True)

# =============================================================================
# 交易记录器
# =============================================================================

class TradeRecorder:
    """交易记录器类"""
    
    def __init__(self):
        self.trades = []
        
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
# 回测引擎
# =============================================================================

def backtest_single_combination(df: pd.DataFrame, params: Dict, show_details: bool = True) -> Tuple[TradeRecorder, Dict]:
    """
    对单个参数组合进行回测
    
    Args:
        df: 1分钟频率数据
        params: 策略参数
        show_details: 是否显示详细进展信息
        
    Returns:
        Tuple[TradeRecorder, Dict]: (交易记录器, 性能统计)
    """
    recorder = TradeRecorder()
    
    # 确保有足够的数据
    min_bars_needed = max(params['window_B'], params['window_S'] * 2)
    if len(df) < min_bars_needed:
        print(f"数据不足: 需要至少 {min_bars_needed} 条记录")
        return recorder, {'total_trades': 0, 'successful_trades': 0, 'score': 0, 'success_ratio': 0}
    
    # 初始化状态
    position = None  # None, 'long', 'short'
    entry_time = None
    entry_price = None
    entry_details = None
    
    # 获取时间范围
    start_time = df.index[min_bars_needed]
    end_time = df.index[-1]
    
    # 进度跟踪变量
    total_bars = len(df) - min_bars_needed
    bars_processed = 0
    last_progress_update = 0
    progress_update_interval = max(500, total_bars // 200)  # 每500条或0.5%更新一次
    
    # 交易统计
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
    
    # 逐分钟遍历数据
    for i in range(min_bars_needed, len(df)):
        current_time = df.index[i]
        current_data = df.iloc[:i+1]  # 包含当前时刻的所有历史数据
        
        # 更新进度
        bars_processed += 1
        
        # 定期显示进度条
        if bars_processed - last_progress_update >= progress_update_interval:
            display_progress_bar(current_time, start_time, end_time, trade_count, successful_trades)
            last_progress_update = bars_processed
        
        # 无仓位时检查入场信号
        if position is None:
            signals = detect_entry_signals(current_data, params)
            
            if signals.get('long_signal'):
                # 记录多单入场
                position = 'long'
                entry_time = current_time
                entry_price = signals['current_price']
                entry_details = signals.get('detailed_params', {})
                trade_count += 1
                long_trades += 1
                
            elif signals.get('short_signal'):
                # 记录空单入场
                position = 'short'
                entry_time = current_time
                entry_price = signals['current_price']
                entry_details = signals.get('detailed_params', {})
                trade_count += 1
                short_trades += 1
        
        # 有仓位时检查出场信号
        elif position in ['long', 'short']:
            exit_result = check_exit_conditions(current_data, position, entry_time, params)
            
            if exit_result.get('should_exit'):
                # 记录出场
                leave_time = current_time
                leave_price = exit_result['current_price']
                
                # 计算盈亏 - 每次投入1元
                investment_amount = 1.0
                if position == 'long':
                    profit_pct = (leave_price - entry_price) / entry_price
                    trade_profit = investment_amount * profit_pct
                    is_successful = leave_price > entry_price
                    long_profit += trade_profit
                    if is_successful:
                        long_wins += 1
                else:  # short
                    profit_pct = (entry_price - leave_price) / entry_price
                    trade_profit = investment_amount * profit_pct
                    is_successful = leave_price < entry_price
                    short_profit += trade_profit
                    if is_successful:
                        short_wins += 1
                
                # 更新资金状态
                current_capital += trade_profit
                min_capital = min(min_capital, current_capital)
                max_capital = max(max_capital, current_capital)
                
                if is_successful:
                    successful_trades += 1
                
                # 构建交易记录
                trade_info = {
                    'WINDOW_B': params['window_B'],
                    'WINDOW_S': params['window_S'],
                    'CRIT': params['crit'],
                    'entry_time': entry_time,
                    'entry_reason': position,
                    'entry_price': entry_price,
                    'leave_time': leave_time,
                    'leave_price': leave_price,
                }
                
                # 添加入场时的详细参数
                if entry_details:
                    if position == 'long':
                        trade_info.update({
                            'price_decline_ratio': entry_details.get('price_decline_ratio', 0),
                            'taker_buy_volume': entry_details.get('current_taker_buy_volume', 0),
                            'taker_buy_ratio': entry_details.get('current_taker_buy_ratio', 0),
                            'bias_ma': entry_details.get('bias_ma', 0),
                            'bias_std': entry_details.get('bias_std', 0)
                        })
                    else:  # short
                        trade_info.update({
                            'price_decline_ratio': entry_details.get('price_rise_ratio', 0),  # 对于空单，使用price_rise_ratio
                            'taker_buy_volume': entry_details.get('current_taker_sell_volume', 0),
                            'taker_buy_ratio': entry_details.get('current_taker_sell_ratio', 0),
                            'bias_ma': entry_details.get('bias_ma', 0),
                            'bias_std': entry_details.get('bias_std', 0)
                        })
                
                recorder.add_trade(trade_info)
                
                # 重置仓位
                position = None
                entry_time = None
                entry_price = None
                entry_details = None
    
    # 显示最终进度并换行
    if bars_processed > 0:
        display_progress_bar(end_time, start_time, end_time, trade_count, successful_trades)
        print()  # 换行，结束进度条
    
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
            'short_profit': short_profit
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
            'short_profit': 0.0
        }
    
    return recorder, performance

# =============================================================================
# 主回测函数
# =============================================================================

def run_full_backtest():
    """运行完整回测"""
    
    print("=" * 80)
    print("Stop Hunt Strategy V1 - 回测程序")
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
    print("\n3. 开始回测...")
    all_results = []
    
    for i, params in enumerate(combinations):
        # 显示当前参数组合
        window_B_desc = get_time_description('window_B', params['window_B'])
        window_S_desc = get_time_description('window_S', params['window_S'])
        print(f"\n{'='*80}")
        print(f"参数组合 [{i+1}/{len(combinations)}]: B={params['window_B']}({window_B_desc}), "
              f"S={params['window_S']}({window_S_desc}), C={params['crit']}")
        print(f"{'='*80}")
        
        try:
            # 运行回测
            recorder, performance = backtest_single_combination(df, params, show_details=True)
            
            # 保存交易记录
            if performance['total_trades'] > 0:
                csv_filename = f"BTCUSDT_B{params['window_B']}_S{params['window_S']}_C{params['crit']}.csv"
                csv_path = os.path.join(TRANSACTIONS_DIR, csv_filename)
                recorder.save_to_csv(csv_path)
            
            # 记录结果
            result = {
                'params': params,
                'performance': performance,
                'param_str': f"B={params['window_B']}, S={params['window_S']}, C={params['crit']}"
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
            print(f"{'─'*40}")
            
        except Exception as e:
            print(f"  错误: {str(e)}")
            continue
    
    # 生成性能摘要
    print("\n4. 生成性能摘要...")
    generate_performance_summary(all_results)
    
    print("\n回测完成!")

# =============================================================================
# 性能摘要生成器
# =============================================================================

def generate_performance_summary(results: List[Dict]):
    """
    生成性能摘要文件
    
    Args:
        results: 回测结果列表
    """
    # 按总收益排序（从高到低）
    sorted_results = sorted(results, key=lambda x: x['performance']['total_profit'], reverse=True)
    
    # 生成摘要文本
    with open(PERFORMANCE_FILE, 'w', encoding='utf-8') as f:
        f.write("Stop Hunt Strategy V1 - 性能摘要报告\n")
        f.write("=" * 100 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"测试参数组合数: {len(results)}\n")
        f.write("=" * 100 + "\n\n")
        
        # 写入表头
        f.write(f"{'排名':<4}{'参数组合':<25}{'总收益':<12}{'交易次数':<8}{'胜率':<8}{'最小资金':<10}{'最大资金':<10}{'做多次数':<8}{'做多胜率':<10}{'做多收益':<12}{'做空次数':<8}{'做空胜率':<10}{'做空收益':<12}\n")
        f.write("-" * 160 + "\n")
        
        # 写入数据
        for i, result in enumerate(sorted_results, 1):
            params = result['params']
            perf = result['performance']
            
            # 构建参数字符串  
            param_str = f"B{params['window_B']},S{params['window_S']},C{params['crit']}"
            
            # 格式化行
            row = (f"{i:<4}{param_str:<25}{perf['total_profit']:<12.4f}{perf['total_trades']:<8}"
                   f"{perf['success_ratio']:<8.2%}{perf['min_capital']:<10.4f}{perf['max_capital']:<10.4f}"
                   f"{perf['long_trades']:<8}{perf['long_win_rate']:<10.2%}{perf['long_profit']:<12.4f}"
                   f"{perf['short_trades']:<8}{perf['short_win_rate']:<10.2%}{perf['short_profit']:<12.4f}")
            f.write(row + "\n")
        
        # 写入统计信息
        f.write("\n" + "=" * 100 + "\n")
        f.write("统计摘要:\n")
        
        # 计算统计数据
        total_trades_all = sum(r['performance']['total_trades'] for r in results)
        successful_trades_all = sum(r['performance']['successful_trades'] for r in results)
        total_profit_all = sum(r['performance']['total_profit'] for r in results)
        avg_success_ratio = successful_trades_all / total_trades_all if total_trades_all > 0 else 0
        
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
            f.write(f"  - 最小资金: {best_perf['min_capital']:.4f}元\n")
            f.write(f"  - 最大资金: {best_perf['max_capital']:.4f}元\n")
        
        f.write(f"\n总体统计:\n")
        f.write(f"  - 总交易次数: {total_trades_all}\n")
        f.write(f"  - 总成功次数: {successful_trades_all}\n")
        f.write(f"  - 总收益: {total_profit_all:.4f}元\n")
        f.write(f"  - 平均成功率: {avg_success_ratio:.2%}\n")
        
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
    
    print(f"性能摘要已保存到: {PERFORMANCE_FILE}")

# =============================================================================
# 主程序入口
# =============================================================================

if __name__ == "__main__":
    run_full_backtest()
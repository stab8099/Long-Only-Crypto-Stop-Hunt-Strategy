#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Price Breakthrough Strategy - 1 Minute Frequency  
基于价格突破的交易策略 - 1分钟频率数据

⚠️  IMPORTANT: THIS IS REFERENCE/DOCUMENTATION ONLY ⚠️
重要：这仅是参考/文档

This module serves as REFERENCE and DOCUMENTATION for the strategy logic.
The ACTUAL strategy implementation used by the backtesting system is in 
optimized_calculations_15m.py.

本模块作为策略逻辑的参考和文档。
回测系统使用的实际策略实现在optimized_calculations_15m.py中。

⚠️  NOTE: Modifications to this file will NOT affect backtest results
注意：修改此文件不会影响回测结果

This module can be used for:
- Strategy development and testing individual conditions
- Real-time trading implementations (separate from backtesting)
- Understanding strategy logic and parameters
- Reference for creating new strategy variants

Core Strategy Features:
1. Data frequency: 1 minute (1分钟频率数据)
2. Strategy executes every minute (每分钟执行策略)
3. Big period: configurable window for trend detection (大周期：可配置的趋势检测窗口)
4. Small period: configurable window for reversal signals (小周期：可配置的反转信号窗口)
5. Implements "one position at a time" rule (一次只持有一个仓位)

Strategy Logic (策略逻辑):
Long Entry Conditions (多单入场条件):
1. Price below big period average (当前价格低于大周期均价)
2. Taker buy volume and ratio rising in big period (大周期内Taker Buy Volume和比率上升)
3. Price reversal in small period using bias Bollinger bands (小周期内价格反转，通过偏差布林带识别)

Short Entry Conditions (空单入场条件):
1. Price above big period average (当前价格高于大周期均价)
2. Taker sell volume and ratio rising in big period (大周期内Taker Sell Volume和比率上升)
3. Price reversal in small period using bias Bollinger bands (小周期内价格反转，通过偏差布林带识别)

Exit Logic (出场逻辑):
- Bias-based exit using Bollinger bands (基于偏差的布林带出场策略)
- Long positions: exit when current_bias < current_bias_ma - crit * current_bias_std (多单：当偏差跌破下轨时出场)
- Short positions: exit when current_bias > current_bias_ma + crit * current_bias_std (空单：当偏差突破上轨时出场)
- This creates symmetric exit conditions based on momentum reversal (基于动量反转的对称出场条件)
- NO fixed holding period - exits are based purely on bias signal reversal (无固定持有期 - 出场完全基于偏差信号反转)

Parameter Options (参数选项):
- window_B: [240, 1440, 4320, 10080, 20160] # [4h, 1d, 3d, 7d, 14d] in minutes
- window_S: [5, 15, 60, 240] # [5m, 15m, 1h, 4h] in minutes  
- crit: [0.2, 0.5, 1.0] # Bollinger band criteria (布林带标准差倍数)

Important Notes:
- All input data (df) is 1-minute frequency (所有输入数据为1分钟频率)
- df contains complete historical data, functions slice internally as needed (包含完整历史数据，函数内部切片)
- This module includes both entry signal detection and simple exit strategies (本模块包含入场信号检测和简单出场策略)
"""

import pandas as pd
import numpy as np

# Import unified indicators (single source of truth)
# 导入统一指标模块（单一事实来源）
try:
    from .indicators import get_15_candle_average as _get_15_candle_average
except ImportError:
    # Fallback for direct execution
    from indicators import get_15_candle_average as _get_15_candle_average

# Import parameter configuration
# 导入参数配置
try:
    from .strategy_price_15m_params import (
        get_param_options, get_param_descriptions,
        validate_params, get_time_description
    )
except ImportError:
    # Fallback for direct execution
    # 直接执行时的回退方案
    from strategy_price_15m_params import (
        get_param_options, get_param_descriptions,
        get_time_description
    )

# =============================================================================
# HELPER FUNCTIONS (辅助函数)
# =============================================================================
# Note: _get_15_candle_average is now imported from unified indicators module
# 注意：_get_15_candle_average 现在从统一指标模块导入

# =============================================================================
# CENTRALIZED CONDITION CALCULATION FUNCTIONS (集中化条件计算函数)
# =============================================================================

def _calculate_condition1_long(df: pd.DataFrame, params: dict, current_idx: int = None) -> tuple:
    """
    Centralized calculation for Long Condition 1: Price below big period average
    长仓条件1：当前价格低于大周期均价
    
    Logic: current_price < price.rolling(window_B).mean()
    逻辑：当前价格 < 大周期价格移动平均线
    
    Args:
        df: DataFrame with price data
        params: Must contain 'window_B' key (必须包含'window_B'键)
        current_idx: Current index in DataFrame, if None uses last index
    
    Returns:
        tuple: (condition_satisfied: bool, current_price: float, big_period_mean: float, price_decline_ratio: float)
    """
    # All parameters must be provided - no defaults
    # 所有参数必须提供 - 无默认值
    if 'window_B' not in params:
        raise ValueError("Parameter 'window_B' is required but not provided")
    window_B = params['window_B']
    
    # If no index specified, use the last available index
    # 如果没有指定索引，使用最后可用索引
    if current_idx is None:
        current_idx = len(df) - 1
    
    # Check if we have sufficient data for calculation
    # 检查是否有足够的数据进行计算
    if len(df) < window_B or current_idx < 14:  # Need at least 15 candles for average
        return False, 0, 0, 0
    
    # Calculate current price and big period rolling mean
    # 计算当前价格和大周期滚动平均价
    # Use 15-candle average instead of single latest candle for smoother signal
    # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
    current_price = _get_15_candle_average(df['close'], current_idx)
    
    # Check if we have valid current price (need at least 15 candles)
    # 检查是否有有效的当前价格（需要至少15根K线）
    if current_price is None:
        return False, 0, 0, 0
    
    big_period_mean_series = df['close'].rolling(window=window_B, min_periods=window_B).mean()
    
    # Check if current_idx is valid for the series
    if current_idx >= len(big_period_mean_series):
        current_idx = len(big_period_mean_series) - 1
    
    big_period_mean = big_period_mean_series.iloc[current_idx]
    
    # Check if rolling mean calculation is valid (has enough data)
    # 检查滚动均值计算是否有效（有足够数据）
    if pd.isna(big_period_mean):
        return False, 0, 0, 0
    
    # Calculate price decline ratio relative to mean
    # 计算相对于均值的价格下跌比例
    if big_period_mean > 0:
        price_decline_ratio = (big_period_mean - current_price) / big_period_mean
        condition_satisfied = current_price < big_period_mean
    else:
        price_decline_ratio = 0
        condition_satisfied = False
    
    return condition_satisfied, current_price, big_period_mean, price_decline_ratio

def _calculate_condition2_long(df: pd.DataFrame, params: dict, current_idx: int = None) -> tuple:
    """
    Centralized calculation for Long Condition 2: Taker buy volume and ratio rising
    长仓条件2：大周期内Taker Buy Volume和比率上升
    
    Logic: taker_buy_volume > taker_buy_volume.rolling(window_B).mean() AND
           taker_buy_ratio > taker_buy_ratio.rolling(window_B).mean()
    
    Args:
        params: Must contain 'window_B' key (必须包含'window_B'键)
    
    Returns:
        tuple: (condition_satisfied: bool, current_taker_buy: float, avg_taker_buy: float, 
                current_taker_ratio: float, avg_taker_ratio: float)
    """
    if 'window_B' not in params:
        raise ValueError("Parameter 'window_B' is required but not provided")
    window_B = params['window_B']
    
    # If no index specified, use the last available index
    # 如果没有指定索引，使用最后可用索引
    if current_idx is None:
        current_idx = len(df) - 1
    
    if len(df) < window_B or current_idx < 14 or 'taker_buy_volume' not in df.columns:
        return False, 0, 0, 0, 0
    
    # Calculate taker buy volume metrics
    # 计算主动买入量指标
    # Use 15-candle average instead of single latest candle for smoother signal
    # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
    current_taker_buy = _get_15_candle_average(df['taker_buy_volume'], current_idx)
    
    # Check if we have valid current taker buy (need at least 15 candles)
    # 检查是否有有效的当前主动买入量（需要至少15根K线）
    if current_taker_buy is None:
        return False, 0, 0, 0, 0
    
    avg_taker_buy_series = df['taker_buy_volume'].rolling(window=window_B, min_periods=window_B).mean()
    
    # Check if current_idx is valid for the series
    if current_idx >= len(avg_taker_buy_series):
        current_idx = len(avg_taker_buy_series) - 1
    
    avg_taker_buy = avg_taker_buy_series.iloc[current_idx]
    
    # Check if rolling mean calculation is valid (has enough data)
    # 检查滚动均值计算是否有效（有足够数据）
    if pd.isna(avg_taker_buy):
        return False, 0, 0, 0, 0
    
    # Calculate taker buy ratio (taker_buy_volume / volume)
    # 计算主动买入比率
    # Use 15-candle average for both taker_buy_volume and volume for consistency
    # 为保持一致性，taker_buy_volume和volume都使用15根K线平均值
    current_volume = _get_15_candle_average(df['volume'], current_idx)
    
    # Check if we have valid current volume
    # 检查是否有有效的当前成交量
    if current_volume is None or current_volume <= 0:
        return False, 0, 0, 0, 0
        
    current_taker_ratio = current_taker_buy / current_volume
    
    # Calculate average taker buy ratio over big period
    # 计算大周期平均主动买入比率
    df_temp = df.copy()
    df_temp['taker_ratio'] = df_temp['taker_buy_volume'] / df_temp['volume'].replace(0, np.nan)
    avg_taker_ratio_series = df_temp['taker_ratio'].rolling(window=window_B, min_periods=window_B).mean()
    
    # Use same index for ratio series
    avg_taker_ratio = avg_taker_ratio_series.iloc[current_idx]
    if pd.isna(avg_taker_ratio):
        return False, 0, 0, 0, 0
    
    # Both conditions must be satisfied
    # 两个条件都必须满足
    volume_condition = current_taker_buy > avg_taker_buy
    ratio_condition = current_taker_ratio > avg_taker_ratio
    condition_satisfied = volume_condition and ratio_condition
    
    return condition_satisfied, current_taker_buy, avg_taker_buy, current_taker_ratio, avg_taker_ratio

def _calculate_condition3_long(df: pd.DataFrame, params: dict, current_idx: int = None) -> tuple:
    """
    Centralized calculation for Long Condition 3: Price reversal using bias Bollinger bands
    长仓条件3：小周期内价格反转，通过偏差布林带识别
    
    Logic: bias > bias_ma + crit * bias_std
           where bias = (close - close.rolling(window_S).mean())
    
    Args:
        params: Must contain 'window_S' and 'crit' keys (必须包含'window_S'和'crit'键)
    
    Returns:
        tuple: (condition_satisfied: bool, bias_value: float, bias_threshold: float, 
                bias_ma: float, bias_std: float)
    """
    if 'window_S' not in params:
        raise ValueError("Parameter 'window_S' is required but not provided")
    if 'crit' not in params:
        raise ValueError("Parameter 'crit' is required but not provided")
    window_S = params['window_S']
    crit = params['crit']
    
    # If no index specified, use the last available index
    # 如果没有指定索引，使用最后可用索引
    if current_idx is None:
        current_idx = len(df) - 1
    
    if len(df) < window_S * 2 or current_idx < 14:  # Need enough data for bias calculation and 15-candle average
        return False, 0, 0, 0, 0
    
    # Calculate price bias (deviation from small period mean)
    # 计算价格偏差（与小周期均线的偏离）
    close_ma_series = df['close'].rolling(window=window_S, min_periods=window_S).mean()
    
    # Check if we have enough data for small period calculation
    # 检查是否有足够的数据进行小周期计算
    if pd.isna(close_ma_series.iloc[-1]):
        return False, 0, 0, 0, 0
    
    bias = df['close'] - close_ma_series
    
    # Calculate bias moving average and standard deviation
    # 计算偏差的移动平均和标准差
    bias_ma_series = bias.rolling(window=window_S, min_periods=window_S).mean()
    bias_std_series = bias.rolling(window=window_S, min_periods=window_S).std()
    
    # Get current values
    # 获取当前值
    # Use 15-candle average for current bias to smooth the signal
    # 使用15根K线平均值计算当前bias以平滑信号
    current_idx = None  # Use most recent data point for exit condition
    current_bias = _get_15_candle_average(bias, current_idx)
    
    # Check if we have valid current bias
    # 检查是否有有效的当前偏差
    if current_bias is None:
        result['exit_reason'] = 'error: insufficient data for bias calculation'  
        return result
    
    # Use the most recent values for bias ma and std
    # 使用最近的偏差移动平均和标准差值
    current_bias_ma = bias_ma_series.iloc[-1]
    current_bias_std = bias_std_series.iloc[-1]
    
    # Check if we have valid calculations (enough data)
    # 检查是否有有效的计算结果（足够数据）
    if pd.isna(current_bias_ma) or pd.isna(current_bias_std):
        return False, 0, 0, 0, 0
    
    # Handle case where std is 0
    # 处理标准差为0的情况
    if current_bias_std == 0:
        current_bias_std = 0.001  # Small positive value to avoid division by zero
    
    # Calculate threshold for reversal signal
    # 计算反转信号阈值
    bias_threshold_long = current_bias_ma + crit * current_bias_std
    
    # Condition: bias exceeds upper Bollinger band (bullish reversal)
    # 条件：偏差超过布林带上轨（看涨反转）
    condition_satisfied = current_bias > bias_threshold_long
    
    return condition_satisfied, current_bias, bias_threshold_long, current_bias_ma, current_bias_std

def _calculate_condition1_short(df: pd.DataFrame, params: dict, current_idx: int = None) -> tuple:
    """
    Centralized calculation for Short Condition 1: Price above big period average
    空仓条件1：当前价格高于大周期均价
    
    Logic: current_price > price.rolling(window_B).mean()
    逻辑：当前价格 > 大周期价格移动平均线
    
    Args:
        params: Must contain 'window_B' key (必须包含'window_B'键)
    
    Returns:
        tuple: (condition_satisfied: bool, current_price: float, big_period_mean: float, price_rise_ratio: float)
    """
    if 'window_B' not in params:
        raise ValueError("Parameter 'window_B' is required but not provided")
    window_B = params['window_B']
    
    # Check if we have sufficient data for calculation
    # 检查是否有足够的数据进行计算
    if len(df) < window_B:
        return False, 0, 0, 0
    
    # Calculate current price and big period rolling mean
    # 计算当前价格和大周期滚动平均价
    # Use 15-candle average instead of single latest candle for smoother signal
    # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
    current_price = _get_15_candle_average(df['close'], current_idx)
    
    # Check if we have valid current price (need at least 15 candles)
    # 检查是否有有效的当前价格（需要至少15根K线）
    if current_price is None:
        return False, 0, 0, 0
    big_period_mean_series = df['close'].rolling(window=window_B, min_periods=window_B).mean()
    # Check if current_idx is valid for the series
    if current_idx >= len(big_period_mean_series):
        current_idx = len(big_period_mean_series) - 1
    
    big_period_mean = big_period_mean_series.iloc[current_idx]
    
    # Check if rolling mean calculation is valid (has enough data)
    # 检查滚动均值计算是否有效（有足够数据）
    if pd.isna(big_period_mean):
        return False, 0, 0, 0
    
    # Calculate price rise ratio relative to mean
    # 计算相对于均值的价格上涨比例
    if big_period_mean > 0:
        price_rise_ratio = (current_price - big_period_mean) / big_period_mean
        condition_satisfied = current_price > big_period_mean
    else:
        price_rise_ratio = 0
        condition_satisfied = False
    
    return condition_satisfied, current_price, big_period_mean, price_rise_ratio

def _calculate_condition2_short(df: pd.DataFrame, params: dict, current_idx: int = None) -> tuple:
    """
    Centralized calculation for Short Condition 2: Taker sell volume and ratio rising
    空仓条件2：大周期内Taker Sell Volume和比率上升
    
    Logic: taker_sell_volume > taker_sell_volume.rolling(window_B).mean() AND
           taker_sell_ratio > taker_sell_ratio.rolling(window_B).mean()
    
    Args:
        params: Must contain 'window_B' key (必须包含'window_B'键)
    
    Returns:
        tuple: (condition_satisfied: bool, current_taker_sell: float, avg_taker_sell: float, 
                current_taker_sell_ratio: float, avg_taker_sell_ratio: float)
    """
    if 'window_B' not in params:
        raise ValueError("Parameter 'window_B' is required but not provided")
    window_B = params['window_B']
    
    # If no index specified, use the last available index
    # 如果没有指定索引，使用最后可用索引
    if current_idx is None:
        current_idx = len(df) - 1
    
    if len(df) < window_B or current_idx < 14 or 'taker_buy_volume' not in df.columns:
        return False, 0, 0, 0, 0
    
    # Calculate taker sell volume (volume - taker_buy_volume)
    # 计算主动卖出量（总量 - 主动买入量）
    df_temp = df.copy()
    df_temp['taker_sell_volume'] = df_temp['volume'] - df_temp['taker_buy_volume']
    df_temp['taker_sell_volume'] = df_temp['taker_sell_volume'].clip(lower=0)  # Ensure non-negative
    
    # Use 15-candle average instead of single latest candle for smoother signal
    # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
    current_taker_sell = _get_15_candle_average(df_temp['taker_sell_volume'], current_idx)
    
    # Check if we have valid current taker sell (need at least 15 candles)
    # 检查是否有有效的当前主动卖出量（需要至少15根K线）
    if current_taker_sell is None:
        return False, 0, 0, 0, 0
        
    avg_taker_sell_series = df_temp['taker_sell_volume'].rolling(window=window_B, min_periods=window_B).mean()
    # Check if current_idx is valid for the series
    if current_idx >= len(avg_taker_sell_series):
        current_idx = len(avg_taker_sell_series) - 1
    
    avg_taker_sell = avg_taker_sell_series.iloc[current_idx]
    
    # Check if rolling mean calculation is valid (has enough data)
    # 检查滚动均值计算是否有效（有足够数据）
    if pd.isna(avg_taker_sell):
        return False, 0, 0, 0, 0
    
    # Calculate taker sell ratio (taker_sell_volume / volume)
    # 计算主动卖出比率
    # Use 15-candle average for both taker_sell_volume and volume for consistency
    # 为保持一致性，taker_sell_volume和volume都使用15根K线平均值
    current_volume = _get_15_candle_average(df['volume'], current_idx)
    
    # Check if we have valid current volume
    # 检查是否有有效的当前成交量
    if current_volume is None or current_volume <= 0:
        return False, 0, 0, 0, 0
        
    current_taker_sell_ratio = current_taker_sell / current_volume
    
    # Calculate average taker sell ratio over big period
    # 计算大周期平均主动卖出比率
    df_temp['taker_sell_ratio'] = df_temp['taker_sell_volume'] / df_temp['volume'].replace(0, np.nan)
    avg_taker_sell_ratio_series = df_temp['taker_sell_ratio'].rolling(window=window_B, min_periods=window_B).mean()
    # Use same index for ratio series
    avg_taker_sell_ratio = avg_taker_sell_ratio_series.iloc[current_idx]
    if pd.isna(avg_taker_sell_ratio):
        return False, 0, 0, 0, 0
    
    # Both conditions must be satisfied
    # 两个条件都必须满足
    volume_condition = current_taker_sell > avg_taker_sell
    ratio_condition = current_taker_sell_ratio > avg_taker_sell_ratio
    condition_satisfied = volume_condition and ratio_condition
    
    return condition_satisfied, current_taker_sell, avg_taker_sell, current_taker_sell_ratio, avg_taker_sell_ratio

def _calculate_condition3_short(df: pd.DataFrame, params: dict, current_idx: int = None) -> tuple:
    """
    Centralized calculation for Short Condition 3: Price reversal using bias Bollinger bands
    空仓条件3：小周期内价格反转，通过偏差布林带识别
    
    Logic: bias < bias_ma - crit * bias_std
           where bias = (close - close.rolling(window_S).mean())
    
    Args:
        params: Must contain 'window_S' and 'crit' keys (必须包含'window_S'和'crit'键)
    
    Returns:
        tuple: (condition_satisfied: bool, bias_value: float, bias_threshold: float, 
                bias_ma: float, bias_std: float)
    """
    if 'window_S' not in params:
        raise ValueError("Parameter 'window_S' is required but not provided")
    if 'crit' not in params:
        raise ValueError("Parameter 'crit' is required but not provided")
    window_S = params['window_S']
    crit = params['crit']
    
    # If no index specified, use the last available index
    # 如果没有指定索引，使用最后可用索引
    if current_idx is None:
        current_idx = len(df) - 1
    
    if len(df) < window_S * 2 or current_idx < 14:  # Need enough data for bias calculation and 15-candle average
        return False, 0, 0, 0, 0
    
    # Calculate price bias (deviation from small period mean)
    # 计算价格偏差（与小周期均线的偏离）
    close_ma_series = df['close'].rolling(window=window_S, min_periods=window_S).mean()
    
    # Check if we have enough data for small period calculation
    # 检查是否有足够的数据进行小周期计算
    if pd.isna(close_ma_series.iloc[-1]):
        return False, 0, 0, 0, 0
    
    bias = df['close'] - close_ma_series
    
    # Calculate bias moving average and standard deviation
    # 计算偏差的移动平均和标准差
    bias_ma_series = bias.rolling(window=window_S, min_periods=window_S).mean()
    bias_std_series = bias.rolling(window=window_S, min_periods=window_S).std()
    
    # Get current values
    # 获取当前值
    # Use 15-candle average for current bias to smooth the signal
    # 使用15根K线平均值计算当前bias以平滑信号
    current_idx = None  # Use most recent data point for exit condition
    current_bias = _get_15_candle_average(bias, current_idx)
    
    # Check if we have valid current bias
    # 检查是否有有效的当前偏差
    if current_bias is None:
        result['exit_reason'] = 'error: insufficient data for bias calculation'  
        return result
    
    # Use the most recent values for bias ma and std
    # 使用最近的偏差移动平均和标准差值
    current_bias_ma = bias_ma_series.iloc[-1]
    current_bias_std = bias_std_series.iloc[-1]
    
    # Check if we have valid calculations (enough data)
    # 检查是否有有效的计算结果（足够数据）
    if pd.isna(current_bias_ma) or pd.isna(current_bias_std):
        return False, 0, 0, 0, 0
    
    # Handle case where std is 0
    # 处理标准差为0的情况
    if current_bias_std == 0:
        current_bias_std = 0.001  # Small positive value to avoid division by zero
    
    # Calculate threshold for reversal signal
    # 计算反转信号阈值
    bias_threshold_short = current_bias_ma - crit * current_bias_std
    
    # Condition: bias falls below lower Bollinger band (bearish reversal)
    # 条件：偏差跌破布林带下轨（看跌反转）
    condition_satisfied = current_bias < bias_threshold_short
    
    return condition_satisfied, current_bias, bias_threshold_short, current_bias_ma, current_bias_std

def check_long_entry_conditions(df: pd.DataFrame, params: dict) -> bool:
    """
    Check long entry conditions using 1-minute frequency data
    检查长仓入场条件（使用1分钟频率数据）
    
    Entry Conditions (入场条件):
    1. Price below big period average (当前价格低于大周期均价)
    2. Taker buy volume and ratio rising (主动买入量和比率上升)
    3. Price reversal in small period using bias Bollinger bands (小周期价格反转)
    
    Args:
        df: 1-minute frequency complete historical data, must contain:
            - open, high, low, close: OHLC price data
            - volume: trading volume
            - taker_buy_volume: active buy volume
        params: strategy parameters:
            - window_B (int): big period window in minutes, default 1440 (1 day)
            - window_S (int): small period window in minutes, default 60 (1 hour)
            - crit (float): Bollinger band multiplier, default 1.0
        
    Returns:
        bool: whether long entry conditions are satisfied
    """
    try:
        # Use centralized condition calculation functions
        # 使用集中化条件计算函数
        condition1, current_price, big_low, decline_ratio = _calculate_condition1_long(df, params, None)
        if not condition1:
            return False
        
        condition2, taker_buy, avg_taker_buy, taker_ratio, avg_taker_ratio = _calculate_condition2_long(df, params, None)
        if not condition2:
            return False
        
        condition3, bias_val, bias_thresh, bias_ma, bias_std = _calculate_condition3_long(df, params, None)
        if not condition3:
            return False

        # All conditions satisfied
        # 所有条件都满足
        return True
        
    except Exception:
        return False

def check_short_entry_conditions(df: pd.DataFrame, params: dict) -> bool:
    """
    Check short entry conditions using 1-minute frequency data
    检查空仓入场条件（使用1分钟频率数据）
    
    Entry Conditions (入场条件):
    1. Price above big period average (当前价格高于大周期均价)
    2. Taker sell volume and ratio rising (主动卖出量和比率上升)
    3. Price reversal in small period using bias Bollinger bands (小周期价格反转)
    
    Args:
        df: 1-minute frequency complete historical data, must contain:
            - open, high, low, close: OHLC price data
            - volume: trading volume
            - taker_buy_volume: active buy volume (used to calculate sell volume)
        params: strategy parameters:
            - window_B (int): big period window in minutes, default 1440 (1 day)
            - window_S (int): small period window in minutes, default 60 (1 hour)
            - crit (float): Bollinger band multiplier, default 1.0
        
    Returns:
        bool: whether short entry conditions are satisfied
    """
    try:
        # Use centralized condition calculation functions
        # 使用集中化条件计算函数
        condition1, current_price, big_high, rise_ratio = _calculate_condition1_short(df, params, None)
        if not condition1:
            return False
        
        condition2, taker_sell, avg_taker_sell, sell_ratio, avg_sell_ratio = _calculate_condition2_short(df, params, None)
        if not condition2:
            return False
        
        condition3, bias_val, bias_thresh, bias_ma, bias_std = _calculate_condition3_short(df, params, None)
        if not condition3:
            return False

        # All conditions satisfied
        # 所有条件都满足
        return True
        
    except Exception:
        return False

def detect_entry_signals(df: pd.DataFrame, params: dict) -> dict:
    """
    Main function for detecting entry signals - implements "one position at a time" rule
    主要入场信号检测函数 - 实现"一次一个仓位"规则
    
    This function focuses on entry signal detection without position management.
    In actual trading, call this function only when no position is held.
    本函数专注于入场信号检测，不包含仓位管理。
    实际交易中，仅在无仓位时调用此函数。
    
    Args:
        df: 1-minute frequency complete historical data
        params: strategy parameter dictionary
        
    Returns:
        dict: entry signal detection results containing:
            - long_signal (bool): whether there's a long entry signal
            - short_signal (bool): whether there's a short entry signal
            - entry_reason (str): entry reason ('long', 'short', 'none')
            - current_price (float): current price
            - signal_strength (dict): condition satisfaction status (for debugging)
            - detailed_params (dict): detailed parameter values when signal is detected
    """
    
    result = {
        'long_signal': False,
        'short_signal': False,
        'entry_reason': 'none',
        # Use 15-candle average instead of single latest candle for smoother signal
        # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
        'current_price': _get_15_candle_average(df['close'], None) if len(df) > 0 else 0.0,
        'signal_strength': {
            'long_conditions': {},
            'short_conditions': {}
        },
        'detailed_params': {}
    }
    
    # Check if sufficient data available
    # 检查是否有足够的数据
    # Validate required parameters
    # 验证必需参数
    required_params = ['window_B', 'window_S', 'crit']
    for param in required_params:
        if param not in params:
            result['error'] = f"Required parameter '{param}' not provided"
            return result
    
    window_B = params['window_B']
    window_S = params['window_S']
    min_bars_needed = max(window_B, window_S * 2)
    
    if len(df) < min_bars_needed:
        return result
    
    # Check long entry conditions
    # 检查长仓入场条件
    long_signal = check_long_entry_conditions(df, params)
    if long_signal:
        result['long_signal'] = True
        result['entry_reason'] = 'long'
        # Get detailed parameters for long signal
        # 获取长仓信号的详细参数
        result['detailed_params'] = get_detailed_long_params(df, params)
    
    # Check short entry conditions (only when no long signal, implements "one position at a time")
    # 检查空仓入场条件（仅在无长仓信号时，实现"一次一个仓位"）
    elif check_short_entry_conditions(df, params):
        result['short_signal'] = True
        result['entry_reason'] = 'short'
        # Get detailed parameters for short signal
        # 获取空仓信号的详细参数
        result['detailed_params'] = get_detailed_short_params(df, params)
    
    return result

def get_detailed_long_params(df: pd.DataFrame, params: dict) -> dict:
    """
    Extract detailed parameter values for long entry signals
    提取长仓入场信号的详细参数值
    
    Args:
        df: 1-minute frequency complete historical data
        params: strategy parameter dictionary
        
    Returns:
        dict: detailed parameter values
    """
    try:
        # Use centralized condition calculation functions to get all parameters
        # 使用集中化条件计算函数获取所有参数
        condition1, current_price, big_mean, decline_ratio = _calculate_condition1_long(df, params, None)
        condition2, taker_buy, avg_taker_buy, taker_ratio, avg_taker_ratio = _calculate_condition2_long(df, params, None)
        condition3, bias_val, bias_thresh, bias_ma, bias_std = _calculate_condition3_long(df, params, None)
        
        return {
            'current_price': current_price,
            'big_period_mean': big_mean,
            'price_decline_ratio': decline_ratio,
            'current_taker_buy_volume': taker_buy,
            'avg_taker_buy_volume': avg_taker_buy,
            'current_taker_buy_ratio': taker_ratio,
            'avg_taker_buy_ratio': avg_taker_ratio,
            'bias_value': bias_val,
            'bias_threshold': bias_thresh,
            'bias_ma': bias_ma,
            'bias_std': bias_std,
            'condition1_satisfied': condition1,
            'condition2_satisfied': condition2,
            'condition3_satisfied': condition3
        }
        
    except Exception as e:
        # Return empty values if calculation fails
        # 计算失败时返回空值
        return {
            'current_price': 0, 'big_period_mean': 0, 'price_decline_ratio': 0,
            'current_taker_buy_volume': 0, 'avg_taker_buy_volume': 0,
            'current_taker_buy_ratio': 0, 'avg_taker_buy_ratio': 0,
            'bias_value': 0, 'bias_threshold': 0, 'bias_ma': 0, 'bias_std': 0,
            'condition1_satisfied': False, 'condition2_satisfied': False, 'condition3_satisfied': False
        }

def get_detailed_short_params(df: pd.DataFrame, params: dict) -> dict:
    """
    Extract detailed parameter values for short entry signals
    提取空仓入场信号的详细参数值
    
    Args:
        df: 1-minute frequency complete historical data
        params: strategy parameter dictionary
        
    Returns:
        dict: detailed parameter values
    """
    try:
        # Use centralized condition calculation functions to get all parameters
        # 使用集中化条件计算函数获取所有参数
        condition1, current_price, big_mean, rise_ratio = _calculate_condition1_short(df, params, None)
        condition2, taker_sell, avg_taker_sell, sell_ratio, avg_sell_ratio = _calculate_condition2_short(df, params, None)
        condition3, bias_val, bias_thresh, bias_ma, bias_std = _calculate_condition3_short(df, params, None)
        
        return {
            'current_price': current_price,
            'big_period_mean': big_mean,
            'price_rise_ratio': rise_ratio,
            'current_taker_sell_volume': taker_sell,
            'avg_taker_sell_volume': avg_taker_sell,
            'current_taker_sell_ratio': sell_ratio,
            'avg_taker_sell_ratio': avg_sell_ratio,
            'bias_value': bias_val,
            'bias_threshold': bias_thresh,
            'bias_ma': bias_ma,
            'bias_std': bias_std,
            'condition1_satisfied': condition1,
            'condition2_satisfied': condition2,
            'condition3_satisfied': condition3
        }
        
    except Exception as e:
        # Return empty values if calculation fails
        # 计算失败时返回空值
        return {
            'current_price': 0, 'big_period_mean': 0, 'price_rise_ratio': 0,
            'current_taker_sell_volume': 0, 'avg_taker_sell_volume': 0,
            'current_taker_sell_ratio': 0, 'avg_taker_sell_ratio': 0,
            'bias_value': 0, 'bias_threshold': 0, 'bias_ma': 0, 'bias_std': 0,
            'condition1_satisfied': False, 'condition2_satisfied': False, 'condition3_satisfied': False
        }

def get_entry_signal_details(df: pd.DataFrame, params: dict) -> dict:
    """
    Get detailed entry signal information for analysis and debugging
    获取详细的入场信号信息用于分析和调试
    
    Args:
        df: 1-minute frequency complete historical data
        params: strategy parameter dictionary
        
    Returns:
        dict: detailed signal analysis results
    """
    
    # Validate required parameters
    # 验证必需参数
    required_params = ['window_B', 'window_S', 'crit']
    for param in required_params:
        if param not in params:
            return {'error': f"Required parameter '{param}' not provided"}
    
    window_B = params['window_B']
    window_S = params['window_S']
    
    details = {
        'data_length': len(df),
        # Use 15-candle average instead of single latest candle for smoother signal
        # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
        'current_price': _get_15_candle_average(df['close'], None) if len(df) > 0 else 0.0,
        'long_analysis': {},
        'short_analysis': {},
        'data_requirements': {
            'window_B': window_B,
            'window_S': window_S,
            'min_bars_needed': max(window_B, window_S * 2),
            'has_sufficient_data': len(df) >= max(window_B, window_S * 2)
        }
    }
    
    if len(df) < max(window_B, window_S * 2):
        details['error'] = 'Insufficient data for analysis'
        return details
    
    # Analyze long conditions using centralized functions
    # 使用集中化函数分析长仓条件
    try:
        # Get all long condition results using centralized functions
        # 使用集中化函数获取所有长仓条件结果
        condition1, current_price, big_mean, decline_ratio = _calculate_condition1_long(df, params, None)
        condition2, taker_buy, avg_taker_buy, taker_ratio, avg_taker_ratio = _calculate_condition2_long(df, params, None)
        condition3, bias_val, bias_thresh, bias_ma, bias_std = _calculate_condition3_long(df, params, None)
        
        details['long_analysis'] = {
            'condition1': {
                'description': 'Price below big period average',
                'current_price': current_price,
                'big_period_mean': big_mean,
                'price_decline_ratio': decline_ratio,
                'satisfied': condition1
            },
            'condition2': {
                'description': 'Taker buy volume and ratio rising',
                'current_taker_buy': taker_buy,
                'avg_taker_buy': avg_taker_buy,
                'current_taker_ratio': taker_ratio,
                'avg_taker_ratio': avg_taker_ratio,
                'satisfied': condition2
            },
            'condition3': {
                'description': 'Price reversal using bias Bollinger bands',
                'bias_value': bias_val,
                'bias_threshold': bias_thresh,
                'bias_ma': bias_ma,
                'bias_std': bias_std,
                'satisfied': condition3
            },
            'overall_satisfied': condition1 and condition2 and condition3
        }
        
    except Exception as e:
        details['long_analysis']['error'] = str(e)
    
    # Analyze short conditions using centralized functions
    # 使用集中化函数分析空仓条件
    try:
        # Get all short condition results using centralized functions
        # 使用集中化函数获取所有空仓条件结果
        condition1, current_price, big_mean, rise_ratio = _calculate_condition1_short(df, params, None)
        condition2, taker_sell, avg_taker_sell, sell_ratio, avg_sell_ratio = _calculate_condition2_short(df, params, None)
        condition3, bias_val, bias_thresh, bias_ma, bias_std = _calculate_condition3_short(df, params, None)
        
        details['short_analysis'] = {
            'condition1': {
                'description': 'Price above big period average',
                'current_price': current_price,
                'big_period_mean': big_mean,
                'price_rise_ratio': rise_ratio,
                'satisfied': condition1
            },
            'condition2': {
                'description': 'Taker sell volume and ratio rising',
                'current_taker_sell': taker_sell,
                'avg_taker_sell': avg_taker_sell,
                'current_taker_sell_ratio': sell_ratio,
                'avg_taker_sell_ratio': avg_sell_ratio,
                'satisfied': condition2
            },
            'condition3': {
                'description': 'Price reversal using bias Bollinger bands',
                'bias_value': bias_val,
                'bias_threshold': bias_thresh,
                'bias_ma': bias_ma,
                'bias_std': bias_std,
                'satisfied': condition3
            },
            'overall_satisfied': condition1 and condition2 and condition3
        }
        
    except Exception as e:
        details['short_analysis']['error'] = str(e)
    
    return details

# =============================================================================
# BIAS-BASED EXIT STRATEGY FUNCTIONS (基于偏差的出场策略函数)
# =============================================================================

def should_exit_long_position(df: pd.DataFrame, entry_time: pd.Timestamp, params: dict) -> dict:
    """
    Check if long position should be exited based on bias-based strategy
    检查多单是否应该基于偏差策略出场
    
    Exit Logic (出场逻辑):
    - Exit when current_bias < current_bias_ma - crit * current_bias_std
    - 当 current_bias < current_bias_ma - crit * current_bias_std 时出场
    - This indicates momentum reversal to the downside (表示动量向下反转)
    - NO fixed holding period - exit based purely on bias signal (无固定持有期 - 纯基于偏差信号出场)
    
    Args:
        df: 1-minute frequency complete historical data (1分钟频率完整历史数据)
        entry_time: timestamp when long position was entered (多单入场时间戳，仅用于记录，不影响出场判断)
        params: strategy parameters containing window_S and crit (策略参数，包含window_S和crit)
        
    Returns:
        dict: exit decision results containing:
            - should_exit (bool): whether position should be exited (是否应该出场)
            - exit_reason (str): reason for exit or 'hold' (出场原因或'持仓')
            - current_price (float): current price for exit (当前出场价格)
            - current_bias (float): current bias value (当前偏差值)
            - bias_threshold (float): bias exit threshold (偏差出场阈值)
            - bias_ma (float): bias moving average (偏差移动平均)
            - bias_std (float): bias standard deviation (偏差标准差)
    """
    # Suppress unused parameter warning - entry_time is for record keeping only
    _ = entry_time
    
    result = {
        'should_exit': False,
        'exit_reason': 'hold',
        # Use 15-candle average instead of single latest candle for smoother signal
        # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
        'current_price': _get_15_candle_average(df['close'], None) if len(df) > 0 else 0.0,
        'current_bias': 0.0,
        'bias_threshold': 0.0,
        'bias_ma': 0.0,
        'bias_std': 0.0
    }
    
    # Validate required parameters (验证必需参数)
    if 'window_S' not in params:
        result['exit_reason'] = 'error: window_S parameter missing'
        return result
    if 'crit' not in params:
        result['exit_reason'] = 'error: crit parameter missing'
        return result
    
    window_S = params['window_S']
    crit = params['crit']
    
    # Check if we have sufficient data (检查是否有足够的数据)
    if len(df) < window_S * 2:
        result['exit_reason'] = 'error: insufficient data for bias calculation'
        return result
    
    # Calculate price bias (deviation from small period mean)
    # 计算价格偏差（与小周期均线的偏离）
    close_ma_series = df['close'].rolling(window=window_S, min_periods=window_S).mean()
    
    # Check if we have enough data for small period calculation
    # 检查是否有足够的数据进行小周期计算
    if pd.isna(close_ma_series.iloc[-1]):
        result['exit_reason'] = 'error: insufficient data for moving average'
        return result
    
    bias = df['close'] - close_ma_series
    
    # Calculate bias moving average and standard deviation
    # 计算偏差的移动平均和标准差
    bias_ma_series = bias.rolling(window=window_S, min_periods=window_S).mean()
    bias_std_series = bias.rolling(window=window_S, min_periods=window_S).std()
    
    # Get current values
    # 获取当前值
    # Use 15-candle average for current bias to smooth the signal
    # 使用15根K线平均值计算当前bias以平滑信号
    current_idx = None  # Use most recent data point for exit condition
    current_bias = _get_15_candle_average(bias, current_idx)
    
    # Check if we have valid current bias
    # 检查是否有有效的当前偏差
    if current_bias is None:
        result['exit_reason'] = 'error: insufficient data for bias calculation'  
        return result
    
    # Use the most recent values for bias ma and std
    # 使用最近的偏差移动平均和标准差值
    current_bias_ma = bias_ma_series.iloc[-1]
    current_bias_std = bias_std_series.iloc[-1]
    
    # Check if we have valid calculations (enough data)
    # 检查是否有有效的计算结果（足够数据）
    if pd.isna(current_bias_ma) or pd.isna(current_bias_std):
        result['exit_reason'] = 'error: invalid bias calculations'
        return result
    
    # Handle case where std is 0
    # 处理标准差为0的情况
    if current_bias_std == 0:
        current_bias_std = 0.001  # Small positive value to avoid division by zero
    
    # Calculate threshold for exit signal (lower Bollinger band)
    # 计算出场信号阈值（布林带下轨）
    bias_threshold = current_bias_ma - crit * current_bias_std
    
    # Update result with calculated values
    # 更新结果的计算值
    result['current_bias'] = current_bias
    result['bias_threshold'] = bias_threshold
    result['bias_ma'] = current_bias_ma
    result['bias_std'] = current_bias_std
    
    # Check exit condition: bias falls below lower Bollinger band
    # 检查出场条件：偏差跌破布林带下轨
    if current_bias < bias_threshold:
        result['should_exit'] = True
        result['exit_reason'] = 'bias_below_lower_band'
    
    return result

def should_exit_short_position(df: pd.DataFrame, entry_time: pd.Timestamp, params: dict) -> dict:
    """
    Check if short position should be exited based on bias-based strategy
    检查空单是否应该基于偏差策略出场
    
    Exit Logic (出场逻辑):
    - Exit when current_bias > current_bias_ma + crit * current_bias_std
    - 当 current_bias > current_bias_ma + crit * current_bias_std 时出场
    - This indicates momentum reversal to the upside (表示动量向上反转)
    - NO fixed holding period - exit based purely on bias signal (无固定持有期 - 纯基于偏差信号出场)
    
    Args:
        df: 1-minute frequency complete historical data (1分钟频率完整历史数据)
        entry_time: timestamp when short position was entered (空单入场时间戳，仅用于记录，不影响出场判断)
        params: strategy parameters containing window_S and crit (策略参数，包含window_S和crit)
        
    Returns:
        dict: exit decision results containing:
            - should_exit (bool): whether position should be exited (是否应该出场)
            - exit_reason (str): reason for exit or 'hold' (出场原因或'持仓')
            - current_price (float): current price for exit (当前出场价格)
            - current_bias (float): current bias value (当前偏差值)
            - bias_threshold (float): bias exit threshold (偏差出场阈值)
            - bias_ma (float): bias moving average (偏差移动平均)
            - bias_std (float): bias standard deviation (偏差标准差)
    """
    # Suppress unused parameter warning - entry_time is for record keeping only
    _ = entry_time
    
    result = {
        'should_exit': False,
        'exit_reason': 'hold',
        # Use 15-candle average instead of single latest candle for smoother signal
        # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
        'current_price': _get_15_candle_average(df['close'], None) if len(df) > 0 else 0.0,
        'current_bias': 0.0,
        'bias_threshold': 0.0,
        'bias_ma': 0.0,
        'bias_std': 0.0
    }
    
    # Validate required parameters (验证必需参数)
    if 'window_S' not in params:
        result['exit_reason'] = 'error: window_S parameter missing'
        return result
    if 'crit' not in params:
        result['exit_reason'] = 'error: crit parameter missing'
        return result
    
    window_S = params['window_S']
    crit = params['crit']
    
    # Check if we have sufficient data (检查是否有足够的数据)
    if len(df) < window_S * 2:
        result['exit_reason'] = 'error: insufficient data for bias calculation'
        return result
    
    # Calculate price bias (deviation from small period mean)
    # 计算价格偏差（与小周期均线的偏离）
    close_ma_series = df['close'].rolling(window=window_S, min_periods=window_S).mean()
    
    # Check if we have enough data for small period calculation
    # 检查是否有足够的数据进行小周期计算
    if pd.isna(close_ma_series.iloc[-1]):
        result['exit_reason'] = 'error: insufficient data for moving average'
        return result
    
    bias = df['close'] - close_ma_series
    
    # Calculate bias moving average and standard deviation
    # 计算偏差的移动平均和标准差
    bias_ma_series = bias.rolling(window=window_S, min_periods=window_S).mean()
    bias_std_series = bias.rolling(window=window_S, min_periods=window_S).std()
    
    # Get current values
    # 获取当前值
    # Use 15-candle average for current bias to smooth the signal
    # 使用15根K线平均值计算当前bias以平滑信号
    current_idx = None  # Use most recent data point for exit condition
    current_bias = _get_15_candle_average(bias, current_idx)
    
    # Check if we have valid current bias
    # 检查是否有有效的当前偏差
    if current_bias is None:
        result['exit_reason'] = 'error: insufficient data for bias calculation'  
        return result
    
    # Use the most recent values for bias ma and std
    # 使用最近的偏差移动平均和标准差值
    current_bias_ma = bias_ma_series.iloc[-1]
    current_bias_std = bias_std_series.iloc[-1]
    
    # Check if we have valid calculations (enough data)
    # 检查是否有有效的计算结果（足够数据）
    if pd.isna(current_bias_ma) or pd.isna(current_bias_std):
        result['exit_reason'] = 'error: invalid bias calculations'
        return result
    
    # Handle case where std is 0
    # 处理标准差为0的情况
    if current_bias_std == 0:
        current_bias_std = 0.001  # Small positive value to avoid division by zero
    
    # Calculate threshold for exit signal (upper Bollinger band)
    # 计算出场信号阈值（布林带上轨）
    bias_threshold = current_bias_ma + crit * current_bias_std
    
    # Update result with calculated values
    # 更新结果的计算值
    result['current_bias'] = current_bias
    result['bias_threshold'] = bias_threshold
    result['bias_ma'] = current_bias_ma
    result['bias_std'] = current_bias_std
    
    # Check exit condition: bias rises above upper Bollinger band
    # 检查出场条件：偏差突破布林带上轨
    if current_bias > bias_threshold:
        result['should_exit'] = True
        result['exit_reason'] = 'bias_above_upper_band'
    
    return result

def check_exit_conditions(df: pd.DataFrame, position_type: str, entry_time: pd.Timestamp, params: dict) -> dict:
    """
    Main function for checking exit conditions for both long and short positions
    检查多单和空单出场条件的主函数
    
    This function provides a unified interface for checking exit conditions regardless of position type.
    It implements bias-based exit strategy using Bollinger bands - NO fixed holding periods.
    本函数提供统一接口检查出场条件，不论仓位类型。
    实现基于偏差布林带的出场策略 - 无固定持有期。
    
    Exit Conditions (出场条件):
    - Long: current_bias < current_bias_ma - crit * current_bias_std
    - Short: current_bias > current_bias_ma + crit * current_bias_std
    - 多单：current_bias < current_bias_ma - crit * current_bias_std
    - 空单：current_bias > current_bias_ma + crit * current_bias_std
    
    Args:
        df: 1-minute frequency complete historical data (1分钟频率完整历史数据)
        position_type: 'long' or 'short' (仓位类型：'long'或'short')
        entry_time: timestamp when position was entered (仓位入场时间戳，仅用于记录)
        params: strategy parameter dictionary containing window_S and crit (策略参数字典，包含window_S和crit)
        
    Returns:
        dict: exit decision results containing:
            - should_exit (bool): whether position should be exited (是否应该出场)
            - exit_reason (str): reason for exit or 'hold' (出场原因或'持仓')
            - position_type (str): type of position being checked (检查的仓位类型)
            - current_price (float): current price for exit (当前出场价格)
            - current_bias (float): current bias value (当前偏差值)
            - bias_threshold (float): bias exit threshold (偏差出场阈值)
            - bias_ma (float): bias moving average (偏差移动平均)
            - bias_std (float): bias standard deviation (偏差标准差)
    """
    
    # Input validation (输入验证)
    if position_type not in ['long', 'short']:
        return {
            'should_exit': False,
            'exit_reason': f'error: invalid position_type "{position_type}", must be "long" or "short"',
            'position_type': position_type,
            'current_price': 0.0,
            'current_bias': 0.0,
            'bias_threshold': 0.0,
            'bias_ma': 0.0,
            'bias_std': 0.0
        }
    
    # Route to appropriate exit function based on position type (根据仓位类型路由到相应的出场函数)
    if position_type == 'long':
        result = should_exit_long_position(df, entry_time, params)
    else:  # position_type == 'short'
        result = should_exit_short_position(df, entry_time, params)
    
    # Add position type to result (在结果中添加仓位类型)
    result['position_type'] = position_type
    
    return result

if __name__ == "__main__":
    print("Price Breakthrough Strategy - 1 Minute Frequency")
    print("价格突破策略 - 1分钟频率")
    print("=" * 60)
    print("\nFeatures (特性):")
    print("✓ Entry signal detection for price breakthrough strategy (价格突破策略入场信号检测)")
    print("✓ Implements 'one position at a time' rule (实现'一次一个仓位'规则)")
    print("✓ Data frequency: 1 minute (数据频率：1分钟)")
    print("✓ Configurable big/small period windows (可配置的大/小周期窗口)")
    print("✓ Bias-based Bollinger band reversal detection (基于偏差的布林带反转检测)")
    print("✓ Taker volume analysis for market sentiment (主动成交量分析市场情绪)")
    
    print("\nRequired data columns (所需数据列):")
    print("- open, high, low, close: OHLC price data (OHLC价格数据)")
    print("- volume: trading volume (交易量)")
    print("- taker_buy_volume: active buy volume (主动买入量)")
    
    print("\nStrategy Logic (策略逻辑):")
    print("Long Entry Conditions (多单入场条件):")
    print("1. Price below big period average (当前价格低于大周期均价)")
    print("2. Taker buy volume and ratio rising (主动买入量和比率上升)")
    print("3. Price reversal using bias Bollinger bands (偏差布林带价格反转)")
    
    print("\nShort Entry Conditions (空单入场条件):")
    print("1. Price above big period average (当前价格高于大周期均价)")
    print("2. Taker sell volume and ratio rising (主动卖出量和比率上升)")
    print("3. Price reversal using bias Bollinger bands (偏差布林带价格反转)")
    
    print("\nParameter Options (参数选项):")
    
    # Load parameter configurations from external file
    # 从外部文件加载参数配置
    param_options = get_param_options()
    param_descriptions = get_param_descriptions()
    
    for param, values in param_options.items():
        desc = param_descriptions[param]
        print(f"- {param} ({desc['name_zh']}, {desc['unit_zh']}): {values}")
        if 'time_mapping' in desc:
            time_mappings = [desc['time_mapping'][v] for v in values if v in desc['time_mapping']]
            print(f"  对应时间: {time_mappings}")
    
    print("\nExample parameter combinations (示例参数组合):")
    print("Note: All parameters must be explicitly provided (注意：所有参数必须显式提供)")
    
    example_params = [
        {'window_B': 1440, 'window_S': 60, 'crit': 1.0},
        {'window_B': 4320, 'window_S': 15, 'crit': 0.5},
        {'window_B': 240, 'window_S': 5, 'crit': 0.2}
    ]
    
    for i, params in enumerate(example_params, 1):
        print(f"Example {i}:")
        for key, value in params.items():
            time_desc = get_time_description(key, value)
            print(f"  - {key}: {value} ({time_desc})")
    
    print("\nUsage examples (使用示例):")
    print("# Import parameter configuration (导入参数配置)")
    print("from strategy_price_1m_params import get_param_options, validate_params")
    print("")
    print("# Create parameters from available options (从可用选项创建参数)")
    print("params = {'window_B': 1440, 'window_S': 60, 'crit': 1.0}")
    print("")
    print("# Validate parameters before use (使用前验证参数)")
    print("is_valid, errors = validate_params(params)")
    print("if not is_valid:")
    print("    print('Parameter errors:', errors)")
    print("    exit(1)")
    print("")
    print("# Detect entry signals (检测入场信号)")
    print("signals = detect_entry_signals(df, params)")
    print("if 'error' in signals:")
    print("    print('Error:', signals['error'])")
    print("elif signals['long_signal']:")
    print("    print('Long entry signal detected (检测到多单入场信号)')")
    print("    print('Entry price:', signals['current_price'])")
    print("elif signals['short_signal']:")
    print("    print('Short entry signal detected (检测到空单入场信号)')")
    print("    print('Entry price:', signals['current_price'])")
    print("")
    print("# Get detailed analysis (获取详细分析)")
    print("details = get_entry_signal_details(df, params)")
    print("if 'error' not in details:")
    print("    print(details['long_analysis'])")
    print("    print(details['short_analysis'])")
    
    print("\nExit Logic (出场逻辑):")
    print("- Bias-based exit: using Bollinger bands to detect momentum reversal")
    print("- 基于偏差的出场：使用布林带检测动量反转")
    print("- Long positions: exit when current_bias < current_bias_ma - crit * current_bias_std")
    print("- Short positions: exit when current_bias > current_bias_ma + crit * current_bias_std")
    print("- 多单：当 current_bias < current_bias_ma - crit * current_bias_std 时出场")
    print("- 空单：当 current_bias > current_bias_ma + crit * current_bias_std 时出场")
    print("- Where bias = current_price - MA(price, window_S)")
    print("- 其中 bias = 当前价格 - 小周期移动平均线")
    print("- NO fixed holding periods - exits based purely on bias signal reversal")
    print("- 无固定持有期 - 出场完全基于偏差信号反转")
    
    print("\nExit Strategy Usage (出场策略使用):")
    print("# Check exit conditions for long position (检查多单出场条件)")
    print("entry_time = pd.Timestamp('2023-01-01 10:00:00')  # Example entry time")
    print("exit_result = check_exit_conditions(df, 'long', entry_time, params)")
    print("if exit_result['should_exit']:")
    print("    print('Exit long position at price:', exit_result['current_price'])")
    print("    print('Exit reason:', exit_result['exit_reason'])")
    print("")
    print("# Check exit conditions for short position (检查空单出场条件)")
    print("exit_result = check_exit_conditions(df, 'short', entry_time, params)")
    print("if exit_result['should_exit']:")
    print("    print('Exit short position at price:', exit_result['current_price'])")
    print("    print('Exit reason:', exit_result['exit_reason'])")
    print("")
    print("# Alternative: use specific position functions (或者：使用特定仓位函数)")
    print("long_exit = should_exit_long_position(df, entry_time, params)")
    print("short_exit = should_exit_short_position(df, entry_time, params)")
    
    print("\nNote (注意事项):")
    print("- This module includes both entry signal detection and simple exit strategies (本模块包含入场信号检测和简单出场策略)")
    print("- Position management should be implemented separately for complete trading system (完整交易系统需要单独实现仓位管理)")
    print("- Use with 1-minute frequency Bitcoin data for best results (建议使用1分钟频率比特币数据获得最佳效果)")
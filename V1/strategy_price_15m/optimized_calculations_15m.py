#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimized Calculations Module for Stop Hunt Strategy V1
高性能计算模块 - Stop Hunt策略V1

⚠️  IMPORTANT: THIS IS THE ACTIVE STRATEGY IMPLEMENTATION ⚠️
重要：这是活跃的策略实现

This module contains the ACTUAL strategy logic used by the backtesting system.
The strategy logic in strategy_price_15m.py is NOT used by the backtest - it serves
as reference/documentation only.

本模块包含回测系统使用的实际策略逻辑。
strategy_price_15m.py中的策略逻辑不被回测使用 - 仅作为参考/文档。

⚠️  CRITICAL: Any strategy modifications must be made here, not in strategy_price_15m.py
关键：任何策略修改必须在这里进行，而不是在strategy_price_15m.py中

This module pre-computes all rolling statistics to eliminate O(n²) complexity
in the backtesting loop. Instead of recalculating rolling means and standard
deviations for each time step, we compute them once for the entire dataset.

Performance Benefits:
- Reduces time complexity from O(n²) to O(n)
- Eliminates redundant pandas rolling operations
- Uses numpy arrays for faster data access
- Significant speed improvement for large datasets

Strategy Logic Implemented Here:
策略逻辑在此处实现：
1. Long Entry: price < big_period_mean AND taker_buy_rising AND bias > upper_bollinger
2. Short Entry: price > big_period_mean AND taker_sell_rising AND bias < lower_bollinger  
3. Long Exit: bias < lower_bollinger
4. Short Exit: bias > upper_bollinger

Author: Stop Hunt Strategy System - Performance Optimized
Date: 2025-01-29
Last Updated: 2025-01-31 (Unified with indicators module)
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import warnings

# Import unified indicators (single source of truth)
# 导入统一指标模块（单一事实来源）
try:
    from .indicators import get_15_candle_average
except ImportError:
    # Fallback for direct execution
    from indicators import get_15_candle_average

# Suppress pandas warnings for performance
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

class OptimizedCalculations:
    """
    Pre-computes and caches all rolling statistics needed for the strategy.
    预计算并缓存策略所需的所有滚动统计量。
    """
    
    def __init__(self, df: pd.DataFrame, params: Dict):
        """
        Initialize with data and parameters, pre-compute all statistics.
        使用数据和参数初始化，预计算所有统计量。
        
        Args:
            df: 1-minute OHLCV data with taker_buy_volume
            params: Strategy parameters (window_B, window_S, crit)
        """
        self.df = df
        self.params = params
        self.data_length = len(df)
        
        # Extract parameters
        self.window_B = params['window_B']
        self.window_S = params['window_S']
        self.crit = params['crit']
        
        # Convert to numpy arrays for faster access
        self.close_prices = df['close'].values.astype(np.float32)
        self.volumes = df['volume'].values.astype(np.float32)
        self.taker_buy_volumes = df['taker_buy_volume'].values.astype(np.float32)
        
        # Pre-compute all rolling statistics
        self._precompute_statistics()
    
    def _precompute_statistics(self):
        """
        Pre-compute all rolling statistics needed for the strategy.
        预计算策略所需的所有滚动统计量。
        """
        print(f"预计算滚动统计量... (数据长度: {self.data_length})")
        
        # 1. Big period (window_B) rolling means for prices
        self.price_mean_B = self._rolling_mean(self.close_prices, self.window_B)
        
        # 2. Big period rolling means for taker buy volumes
        self.taker_buy_mean_B = self._rolling_mean(self.taker_buy_volumes, self.window_B)
        
        # 3. Calculate taker buy ratios and their rolling means
        # Avoid division by zero
        volume_safe = np.where(self.volumes > 0, self.volumes, 1e-8)
        self.taker_buy_ratios = self.taker_buy_volumes / volume_safe
        self.taker_buy_ratio_mean_B = self._rolling_mean(self.taker_buy_ratios, self.window_B)
        
        # 4. Calculate taker sell volumes and ratios
        self.taker_sell_volumes = self.volumes - self.taker_buy_volumes
        volume_safe = np.where(self.volumes > 0, self.volumes, 1e-8)
        self.taker_sell_ratios = self.taker_sell_volumes / volume_safe
        self.taker_sell_mean_B = self._rolling_mean(self.taker_sell_volumes, self.window_B)
        self.taker_sell_ratio_mean_B = self._rolling_mean(self.taker_sell_ratios, self.window_B)
        
        # 5. Small period (window_S) rolling means for prices
        self.price_mean_S = self._rolling_mean(self.close_prices, self.window_S)
        
        # 6. Calculate bias (deviation from small period mean)
        self.bias = self.close_prices - self.price_mean_S
        
        # 7. Rolling means and stds for bias
        self.bias_mean_S = self._rolling_mean(self.bias, self.window_S)
        self.bias_std_S = self._rolling_std(self.bias, self.window_S)
        
        print("滚动统计量预计算完成")
    
    # Note: _get_15_candle_average is now imported from unified indicators module
    # 注意：_get_15_candle_average 现在从统一指标模块导入
    # 
    # This eliminates code duplication and ensures consistency across all modules
    # 这消除了代码重复并确保所有模块之间的一致性
    
    def _rolling_mean(self, data: np.ndarray, window: int) -> np.ndarray:
        """
        Efficient rolling mean calculation using numpy.
        使用numpy的高效滚动均值计算。
        """
        # Use pandas for initial calculation, then convert to numpy
        series = pd.Series(data, dtype=np.float32)
        rolling_mean = series.rolling(window=window, min_periods=window).mean()
        return rolling_mean.values.astype(np.float32)
    
    def _rolling_std(self, data: np.ndarray, window: int) -> np.ndarray:
        """
        Efficient rolling standard deviation calculation using numpy.
        使用numpy的高效滚动标准差计算。
        """
        # Use pandas for initial calculation, then convert to numpy
        series = pd.Series(data, dtype=np.float32)
        rolling_std = series.rolling(window=window, min_periods=window).std()
        # Handle zero std values
        result = rolling_std.values.astype(np.float32)
        result = np.where(result == 0, 0.001, result)  # Avoid division by zero
        return result
    
    def get_long_entry_signals(self, i: int) -> Tuple[bool, Dict]:
        """
        Fast calculation of long entry signals for time index i.
        快速计算时间索引i的多头入场信号。
        
        Returns:
            Tuple[bool, Dict]: (has_signal, signal_details)
        """
        # Check if we have enough data for rolling calculations
        min_data_needed = max(self.window_B, self.window_S * 2)
        if i < min_data_needed:
            return False, {}
        
        # Check if we have enough data for 15-candle average (需要至少14根历史K线+1根当前K线)
        if i < 14:
            return False, {}
        
        # Condition 1: Price below big period average
        # Use 15-candle average instead of single latest candle for smoother signal
        # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
        current_price = get_15_candle_average(self.close_prices, i)
        big_period_mean = self.price_mean_B[i]
        
        if np.isnan(big_period_mean) or current_price >= big_period_mean:
            return False, {}
        
        # Condition 2: Taker buy volume and ratio rising
        # Use 15-candle average for both taker_buy_volume and volume for consistency
        # 为保持一致性，taker_buy_volume和volume都使用15根K线平均值
        current_taker_buy = get_15_candle_average(self.taker_buy_volumes, i)
        avg_taker_buy = self.taker_buy_mean_B[i]
        current_taker_ratio = get_15_candle_average(self.taker_buy_ratios, i)
        avg_taker_ratio = self.taker_buy_ratio_mean_B[i]
        
        if (np.isnan(avg_taker_buy) or np.isnan(avg_taker_ratio) or 
            current_taker_buy <= avg_taker_buy or current_taker_ratio <= avg_taker_ratio):
            return False, {}
        
        # Condition 3: Bias above upper Bollinger band
        # Use 15-candle average for current bias to smooth the signal
        # 使用15根K线平均值计算当前bias以平滑信号
        current_bias = get_15_candle_average(self.bias, i)
        bias_ma = self.bias_mean_S[i]
        bias_std = self.bias_std_S[i]
        
        if np.isnan(bias_ma) or np.isnan(bias_std):
            return False, {}
        
        bias_threshold = bias_ma + self.crit * bias_std
        if current_bias <= bias_threshold:
            return False, {}
        
        # All conditions met - return signal details
        price_decline_ratio = (big_period_mean - current_price) / big_period_mean if big_period_mean > 0 else 0
        
        signal_details = {
            'current_price': current_price,
            'big_period_mean': big_period_mean,
            'price_decline_ratio': price_decline_ratio,
            'current_taker_buy_volume': current_taker_buy,
            'current_taker_buy_ratio': current_taker_ratio,
            'bias_ma': bias_ma,
            'bias_std': bias_std
        }
        
        return True, signal_details
    
    def get_short_entry_signals(self, i: int) -> Tuple[bool, Dict]:
        """
        Fast calculation of short entry signals for time index i.
        快速计算时间索引i的空头入场信号。
        
        Returns:
            Tuple[bool, Dict]: (has_signal, signal_details)
        """
        # Check if we have enough data for rolling calculations
        min_data_needed = max(self.window_B, self.window_S * 2)
        if i < min_data_needed:
            return False, {}
        
        # Check if we have enough data for 15-candle average (需要至少14根历史K线+1根当前K线)
        if i < 14:
            return False, {}
        
        # Condition 1: Price above big period average
        # Use 15-candle average instead of single latest candle for smoother signal
        # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
        current_price = get_15_candle_average(self.close_prices, i)
        big_period_mean = self.price_mean_B[i]
        
        if np.isnan(big_period_mean) or current_price <= big_period_mean:
            return False, {}
        
        # Condition 2: Taker sell volume and ratio rising
        # Use 15-candle average for both taker_sell_volume and volume for consistency
        # 为保持一致性，taker_sell_volume和volume都使用15根K线平均值
        current_taker_sell = get_15_candle_average(self.taker_sell_volumes, i)
        avg_taker_sell = self.taker_sell_mean_B[i]
        current_taker_sell_ratio = get_15_candle_average(self.taker_sell_ratios, i)
        avg_taker_sell_ratio = self.taker_sell_ratio_mean_B[i]
        
        if (np.isnan(avg_taker_sell) or np.isnan(avg_taker_sell_ratio) or 
            current_taker_sell <= avg_taker_sell or current_taker_sell_ratio <= avg_taker_sell_ratio):
            return False, {}
        
        # Condition 3: Bias below lower Bollinger band
        # Use 15-candle average for current bias to smooth the signal
        # 使用15根K线平均值计算当前bias以平滑信号
        current_bias = get_15_candle_average(self.bias, i)
        bias_ma = self.bias_mean_S[i]
        bias_std = self.bias_std_S[i]
        
        if np.isnan(bias_ma) or np.isnan(bias_std):
            return False, {}
        
        bias_threshold = bias_ma - self.crit * bias_std
        if current_bias >= bias_threshold:
            return False, {}
        
        # All conditions met - return signal details
        price_rise_ratio = (current_price - big_period_mean) / big_period_mean if big_period_mean > 0 else 0
        
        # Get taker buy data using 15-candle average for consistency
        current_taker_buy = get_15_candle_average(self.taker_buy_volumes, i)
        current_taker_buy_ratio = get_15_candle_average(self.taker_buy_ratios, i)
        
        signal_details = {
            'current_price': current_price,
            'big_period_mean': big_period_mean,
            'price_rise_ratio': price_rise_ratio,
            'current_taker_sell_volume': current_taker_sell,
            'current_taker_sell_ratio': current_taker_sell_ratio,
            'current_taker_buy_volume': current_taker_buy,
            'current_taker_buy_ratio': current_taker_buy_ratio,
            'bias_ma': bias_ma,
            'bias_std': bias_std
        }
        
        return True, signal_details
    
    def check_long_exit(self, i: int) -> Tuple[bool, float]:
        """
        Fast calculation of long exit conditions for time index i.
        快速计算时间索引i的多头出场条件。
        
        Returns:
            Tuple[bool, float]: (should_exit, current_price)
        """
        if i >= self.data_length:
            return False, 0.0
        
        # Check if we have enough data for 15-candle average (需要至少14根历史K线+1根当前K线)
        if i < 14:
            return False, 0.0
        
        # Use 15-candle average instead of single latest candle for smoother signal
        # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
        current_price = get_15_candle_average(self.close_prices, i)
        # Use 15-candle average for current bias to smooth the signal
        # 使用15根K线平均值计算当前bias以平滑信号
        current_bias = get_15_candle_average(self.bias, i)
        bias_ma = self.bias_mean_S[i]
        bias_std = self.bias_std_S[i]
        
        if np.isnan(bias_ma) or np.isnan(bias_std):
            return False, current_price
        
        # Exit condition: bias < bias_ma - crit * bias_std
        exit_threshold = bias_ma - self.crit * bias_std
        should_exit = current_bias < exit_threshold
        
        return should_exit, current_price
    
    def check_short_exit(self, i: int) -> Tuple[bool, float]:
        """
        Fast calculation of short exit conditions for time index i.
        快速计算时间索引i的空头出场条件。
        
        Returns:
            Tuple[bool, float]: (should_exit, current_price)
        """
        if i >= self.data_length:
            return False, 0.0
        
        # Check if we have enough data for 15-candle average (需要至少14根历史K线+1根当前K线)
        if i < 14:
            return False, 0.0
        
        # Use 15-candle average instead of single latest candle for smoother signal
        # 使用15根K线平均值而非单个最新K线以获得更平滑的信号
        current_price = get_15_candle_average(self.close_prices, i)
        # Use 15-candle average for current bias to smooth the signal
        # 使用15根K线平均值计算当前bias以平滑信号
        current_bias = get_15_candle_average(self.bias, i)
        bias_ma = self.bias_mean_S[i]
        bias_std = self.bias_std_S[i]
        
        if np.isnan(bias_ma) or np.isnan(bias_std):
            return False, current_price
        
        # Exit condition: bias > bias_ma + crit * bias_std
        exit_threshold = bias_ma + self.crit * bias_std
        should_exit = current_bias > exit_threshold
        
        return should_exit, current_price
    
    def get_minimum_data_requirement(self) -> int:
        """
        Get the minimum amount of data needed for calculations.
        获取计算所需的最少数据量。
        
        Updated to account for 15-candle average requirement (14 historical + 1 current)
        更新以考虑15根K线平均值需求（14根历史+1根当前）
        """
        return max(self.window_B, self.window_S * 2, 14)
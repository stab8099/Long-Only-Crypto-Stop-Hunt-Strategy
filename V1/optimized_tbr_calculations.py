#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimized TBR Calculations Module for Stop Hunt Strategy V1
TBR策略高性能计算模块 - Stop Hunt策略V1

This module pre-computes all rolling statistics needed for the TBR (Taker Buy Ratio) 
breakthrough strategy to eliminate O(n²) complexity in the backtesting loop.

TBR Strategy Features:
- Small period taker buy MA breakthrough big period taker buy MA Bollinger bands
- Bias-based exit using price deviation Bollinger bands
- Optimized for 1-minute frequency data

Performance Benefits:
- Reduces time complexity from O(n²) to O(n)
- Eliminates 28+ redundant rolling operations per iteration
- Uses numpy arrays for faster data access
- Expected 50-90% execution time reduction

Author: Stop Hunt Strategy System - TBR Optimized
Date: 2025-01-29
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import warnings

# Suppress pandas warnings for performance
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

class OptimizedTBRCalculations:
    """
    Pre-computes and caches all rolling statistics needed for the TBR strategy.
    预计算并缓存TBR策略所需的所有滚动统计量。
    
    This class eliminates the O(n²) complexity by computing all rolling statistics
    once during initialization, then providing O(1) access during backtesting.
    """
    
    def __init__(self, df: pd.DataFrame, params: Dict):
        """
        Initialize with data and parameters, pre-compute all TBR statistics.
        使用数据和参数初始化，预计算所有TBR统计量。
        
        Args:
            df: 1-minute OHLCV data with taker_buy_volume
            params: TBR strategy parameters (window_B, window_S, crit)
        """
        self.df = df
        self.params = params
        self.data_length = len(df)
        
        # Extract parameters
        self.window_B = params['window_B']  # Big period window
        self.window_S = params['window_S']  # Small period window  
        self.crit = params['crit']          # Bollinger band multiplier
        
        # Convert to numpy arrays for faster access (use float32 to save memory)
        self.close_prices = df['close'].values.astype(np.float32)
        self.volumes = df['volume'].values.astype(np.float32)
        self.taker_buy_volumes = df['taker_buy_volume'].values.astype(np.float32)
        
        # Calculate derived arrays
        self.taker_sell_volumes = self.volumes - self.taker_buy_volumes
        self.taker_sell_volumes = np.maximum(self.taker_sell_volumes, 0)  # Ensure non-negative
        
        # Calculate ratios with safe division
        volume_safe = np.where(self.volumes > 0, self.volumes, 1e-8)
        self.taker_buy_ratios = self.taker_buy_volumes / volume_safe
        self.taker_sell_ratios = self.taker_sell_volumes / volume_safe
        
        # Pre-compute all rolling statistics
        self._precompute_statistics()
    
    def _precompute_statistics(self):
        """
        Pre-compute all rolling statistics needed for TBR strategy.
        预计算TBR策略所需的所有滚动统计量。
        """
        print(f"预计算TBR滚动统计量... (数据长度: {self.data_length})")
        
        # =======================================
        # 1. Price Statistics (价格统计量)
        # =======================================
        
        # Close price rolling means for both big and small periods
        self.close_mean_B = self._rolling_mean(self.close_prices, self.window_B)
        self.close_mean_S = self._rolling_mean(self.close_prices, self.window_S)
        
        # =======================================
        # 2. Taker Buy Statistics (主动买入统计量)
        # =======================================
        
        # Taker buy volume rolling means
        self.taker_buy_mean_B = self._rolling_mean(self.taker_buy_volumes, self.window_B)
        self.taker_buy_mean_S = self._rolling_mean(self.taker_buy_volumes, self.window_S)
        
        # Taker buy ratio rolling means
        self.taker_buy_ratio_mean_B = self._rolling_mean(self.taker_buy_ratios, self.window_B)
        
        # =======================================
        # 3. Taker Sell Statistics (主动卖出统计量)
        # =======================================
        
        # Taker sell volume rolling means
        self.taker_sell_mean_B = self._rolling_mean(self.taker_sell_volumes, self.window_B)
        
        # Taker sell ratio rolling means
        self.taker_sell_ratio_mean_B = self._rolling_mean(self.taker_sell_ratios, self.window_B)
        
        # =======================================
        # 4. TBR Bias Statistics (TBR偏差统计量)
        # =======================================
        
        # Calculate taker buy bias: small period MA - big period MA
        # This is the key signal for TBR breakthrough detection
        self.taker_buy_bias = self.taker_buy_mean_S - self.taker_buy_mean_B
        
        # Rolling mean and std of taker buy bias (for Bollinger bands)
        self.taker_buy_bias_mean_B = self._rolling_mean(self.taker_buy_bias, self.window_B)
        self.taker_buy_bias_std_B = self._rolling_std(self.taker_buy_bias, self.window_B)
        
        # =======================================
        # 5. Price Bias Statistics (价格偏差统计量)
        # =======================================
        
        # Calculate price bias: current price - small period MA
        # Used for exit signal detection
        self.price_bias = self.close_prices - self.close_mean_S
        
        # Rolling mean and std of price bias (for exit Bollinger bands)
        self.price_bias_mean_S = self._rolling_mean(self.price_bias, self.window_S)
        self.price_bias_std_S = self._rolling_std(self.price_bias, self.window_S)
        
        print(f"TBR统计量预计算完成!")
    
    def _rolling_mean(self, data: np.ndarray, window: int) -> np.ndarray:
        """
        Efficient rolling mean calculation using pandas then converting to numpy.
        使用pandas进行高效滚动均值计算，然后转换为numpy数组。
        """
        series = pd.Series(data, dtype=np.float32)
        rolling_mean = series.rolling(window=window, min_periods=window).mean()
        return rolling_mean.values.astype(np.float32)
    
    def _rolling_std(self, data: np.ndarray, window: int) -> np.ndarray:
        """
        Efficient rolling standard deviation calculation.
        高效滚动标准差计算。
        """
        series = pd.Series(data, dtype=np.float32)
        rolling_std = series.rolling(window=window, min_periods=window).std()
        # Handle zero std values to avoid division by zero
        result = rolling_std.values.astype(np.float32)
        result = np.where(result == 0, 0.001, result)
        return result
    
    def get_minimum_data_requirement(self) -> int:
        """
        Get minimum number of data points needed for TBR calculations.
        获取TBR计算所需的最小数据点数。
        """
        # Need enough data for the largest window requirement
        return max(self.window_B, self.window_S * 2)
    
    def is_data_sufficient(self, i: int) -> bool:
        """
        Check if there's sufficient data at index i for TBR calculations.
        检查索引i处是否有足够的数据进行TBR计算。
        """
        return i >= self.get_minimum_data_requirement()
    
    # =========================================================================
    # FAST TBR ENTRY SIGNAL DETECTION (快速TBR入场信号检测)
    # =========================================================================
    
    def get_tbr_long_entry_signals(self, i: int) -> Tuple[bool, Dict]:
        """
        Fast calculation of TBR long entry signals for time index i.
        快速计算时间索引i的TBR多头入场信号。
        
        TBR Long Entry Conditions:
        1. Price below big period average
        2. Taker buy volume and ratio rising
        3. Taker buy ratio breakthrough upward (small MA > big MA + crit*std)
        
        Returns:
            Tuple[bool, Dict]: (has_signal, signal_details)
        """
        # Check if we have enough data
        if not self.is_data_sufficient(i):
            return False, {}
        
        # Condition 1: Price below big period average
        current_price = self.close_prices[i]
        big_period_mean = self.close_mean_B[i]
        
        if np.isnan(big_period_mean) or current_price >= big_period_mean:
            return False, {}
        
        # Condition 2: Taker buy volume and ratio rising
        current_taker_buy = self.taker_buy_volumes[i]
        avg_taker_buy = self.taker_buy_mean_B[i]
        current_taker_ratio = self.taker_buy_ratios[i]
        avg_taker_ratio = self.taker_buy_ratio_mean_B[i]
        
        if (np.isnan(avg_taker_buy) or np.isnan(avg_taker_ratio) or
            current_taker_buy <= avg_taker_buy or current_taker_ratio <= avg_taker_ratio):
            return False, {}
        
        # Condition 3: Taker buy bias breakthrough upward (Bollinger band upper)
        current_bias = self.taker_buy_bias[i]
        bias_mean = self.taker_buy_bias_mean_B[i]
        bias_std = self.taker_buy_bias_std_B[i]
        
        if np.isnan(bias_mean) or np.isnan(bias_std):
            return False, {}
        
        # Calculate upper Bollinger band threshold
        bias_threshold_upper = bias_mean + self.crit * bias_std
        
        # Check if bias breaks above upper band (bullish breakthrough)
        if current_bias <= bias_threshold_upper:
            return False, {}
        
        # All conditions satisfied - return signal with details
        signal_details = {
            'current_price': current_price,
            'big_period_mean': big_period_mean,
            'price_decline_ratio': (big_period_mean - current_price) / big_period_mean if big_period_mean > 0 else 0,
            'current_taker_buy_volume': current_taker_buy,
            'avg_taker_buy_volume': avg_taker_buy,
            'current_taker_buy_ratio': current_taker_ratio,
            'avg_taker_buy_ratio': avg_taker_ratio,
            'bias_value': current_bias,
            'bias_threshold': bias_threshold_upper,
            'bias_ma': bias_mean,
            'bias_std': bias_std
        }
        
        return True, signal_details
    
    def get_tbr_short_entry_signals(self, i: int) -> Tuple[bool, Dict]:
        """
        Fast calculation of TBR short entry signals for time index i.
        快速计算时间索引i的TBR空头入场信号。
        
        TBR Short Entry Conditions:
        1. Price above big period average
        2. Taker sell volume and ratio rising
        3. Taker buy ratio breakthrough downward (small MA < big MA - crit*std)
        
        Returns:
            Tuple[bool, Dict]: (has_signal, signal_details)
        """
        # Check if we have enough data
        if not self.is_data_sufficient(i):
            return False, {}
        
        # Condition 1: Price above big period average
        current_price = self.close_prices[i]
        big_period_mean = self.close_mean_B[i]
        
        if np.isnan(big_period_mean) or current_price <= big_period_mean:
            return False, {}
        
        # Condition 2: Taker sell volume and ratio rising
        current_taker_sell = self.taker_sell_volumes[i]
        avg_taker_sell = self.taker_sell_mean_B[i]
        current_sell_ratio = self.taker_sell_ratios[i]
        avg_sell_ratio = self.taker_sell_ratio_mean_B[i]
        
        if (np.isnan(avg_taker_sell) or np.isnan(avg_sell_ratio) or
            current_taker_sell <= avg_taker_sell or current_sell_ratio <= avg_sell_ratio):
            return False, {}
        
        # Condition 3: Taker buy bias breakthrough downward (Bollinger band lower)
        current_bias = self.taker_buy_bias[i]
        bias_mean = self.taker_buy_bias_mean_B[i]
        bias_std = self.taker_buy_bias_std_B[i]
        
        if np.isnan(bias_mean) or np.isnan(bias_std):
            return False, {}
        
        # Calculate lower Bollinger band threshold
        bias_threshold_lower = bias_mean - self.crit * bias_std
        
        # Check if bias breaks below lower band (bearish breakthrough)
        if current_bias >= bias_threshold_lower:
            return False, {}
        
        # All conditions satisfied - return signal with details
        signal_details = {
            'current_price': current_price,
            'big_period_mean': big_period_mean,
            'price_rise_ratio': (current_price - big_period_mean) / big_period_mean if big_period_mean > 0 else 0,
            'current_taker_sell_volume': current_taker_sell,
            'avg_taker_sell_volume': avg_taker_sell,
            'current_taker_sell_ratio': current_sell_ratio,
            'avg_taker_sell_ratio': avg_sell_ratio,
            'bias_value': current_bias,
            'bias_threshold': bias_threshold_lower,
            'bias_ma': bias_mean,
            'bias_std': bias_std
        }
        
        return True, signal_details
    
    # =========================================================================
    # FAST TBR EXIT SIGNAL DETECTION (快速TBR出场信号检测)
    # =========================================================================
    
    def check_tbr_long_exit(self, i: int) -> Tuple[bool, float]:
        """
        Fast calculation of TBR long exit signals for time index i.
        快速计算时间索引i的TBR多头出场信号。
        
        TBR Long Exit Logic:
        - Exit when price_bias < price_bias_ma - crit * price_bias_std
        - Based on price deviation from small period moving average
        - Uses Bollinger bands for momentum reversal detection
        
        Returns:
            Tuple[bool, float]: (should_exit, current_price)
        """
        # Check if we have enough data
        if not self.is_data_sufficient(i):
            return False, 0.0
        
        current_price = self.close_prices[i]
        
        # Get price bias and its Bollinger band components
        current_price_bias = self.price_bias[i]
        price_bias_mean = self.price_bias_mean_S[i]
        price_bias_std = self.price_bias_std_S[i]
        
        # Check for valid calculations
        if np.isnan(price_bias_mean) or np.isnan(price_bias_std):
            return False, current_price
        
        # Calculate lower Bollinger band threshold for exit
        exit_threshold = price_bias_mean - self.crit * price_bias_std
        
        # Exit when price bias falls below lower band (momentum reversal)
        should_exit = current_price_bias < exit_threshold
        
        return should_exit, current_price
    
    def check_tbr_short_exit(self, i: int) -> Tuple[bool, float]:
        """
        Fast calculation of TBR short exit signals for time index i.
        快速计算时间索引i的TBR空头出场信号。
        
        TBR Short Exit Logic:
        - Exit when price_bias > price_bias_ma + crit * price_bias_std
        - Based on price deviation from small period moving average
        - Uses Bollinger bands for momentum reversal detection
        
        Returns:
            Tuple[bool, float]: (should_exit, current_price)
        """
        # Check if we have enough data
        if not self.is_data_sufficient(i):
            return False, 0.0
        
        current_price = self.close_prices[i]
        
        # Get price bias and its Bollinger band components
        current_price_bias = self.price_bias[i]
        price_bias_mean = self.price_bias_mean_S[i]
        price_bias_std = self.price_bias_std_S[i]
        
        # Check for valid calculations
        if np.isnan(price_bias_mean) or np.isnan(price_bias_std):
            return False, current_price
        
        # Calculate upper Bollinger band threshold for exit
        exit_threshold = price_bias_mean + self.crit * price_bias_std
        
        # Exit when price bias rises above upper band (momentum reversal)
        should_exit = current_price_bias > exit_threshold
        
        return should_exit, current_price
    
    # =========================================================================
    # UTILITY METHODS (工具方法)
    # =========================================================================
    
    def get_statistics_summary(self, i: int) -> Dict:
        """
        Get a summary of all statistics at time index i for debugging.
        获取时间索引i处所有统计量的摘要用于调试。
        """
        if not self.is_data_sufficient(i):
            return {'error': 'Insufficient data'}
        
        return {
            'index': i,
            'timestamp': self.df.index[i] if hasattr(self.df, 'index') else f'index_{i}',
            'close_price': self.close_prices[i],
            'close_mean_B': self.close_mean_B[i],
            'close_mean_S': self.close_mean_S[i],
            'taker_buy_volume': self.taker_buy_volumes[i],
            'taker_buy_mean_B': self.taker_buy_mean_B[i],
            'taker_buy_mean_S': self.taker_buy_mean_S[i],
            'taker_buy_ratio': self.taker_buy_ratios[i],
            'taker_buy_ratio_mean_B': self.taker_buy_ratio_mean_B[i],
            'taker_sell_volume': self.taker_sell_volumes[i],
            'taker_sell_mean_B': self.taker_sell_mean_B[i],
            'taker_sell_ratio': self.taker_sell_ratios[i],
            'taker_sell_ratio_mean_B': self.taker_sell_ratio_mean_B[i],
            'taker_buy_bias': self.taker_buy_bias[i],
            'taker_buy_bias_mean_B': self.taker_buy_bias_mean_B[i],
            'taker_buy_bias_std_B': self.taker_buy_bias_std_B[i],
            'price_bias': self.price_bias[i],
            'price_bias_mean_S': self.price_bias_mean_S[i],
            'price_bias_std_S': self.price_bias_std_S[i]
        }
    
    def validate_calculations(self) -> Dict:
        """
        Validate all pre-computed statistics for debugging.
        验证所有预计算统计量用于调试。
        """
        validation_results = {
            'data_length': self.data_length,
            'window_B': self.window_B,
            'window_S': self.window_S,
            'crit': self.crit,
            'min_data_required': self.get_minimum_data_requirement(),
            'statistics_validation': {}
        }
        
        # Check each statistic array
        stats_to_check = {
            'close_mean_B': self.close_mean_B,
            'close_mean_S': self.close_mean_S,
            'taker_buy_mean_B': self.taker_buy_mean_B,
            'taker_buy_mean_S': self.taker_buy_mean_S,
            'taker_buy_ratio_mean_B': self.taker_buy_ratio_mean_B,
            'taker_sell_mean_B': self.taker_sell_mean_B,
            'taker_sell_ratio_mean_B': self.taker_sell_ratio_mean_B,
            'taker_buy_bias': self.taker_buy_bias,
            'taker_buy_bias_mean_B': self.taker_buy_bias_mean_B,
            'taker_buy_bias_std_B': self.taker_buy_bias_std_B,
            'price_bias': self.price_bias,
            'price_bias_mean_S': self.price_bias_mean_S,
            'price_bias_std_S': self.price_bias_std_S
        }
        
        for name, array in stats_to_check.items():
            validation_results['statistics_validation'][name] = {
                'length': len(array),
                'has_nan': np.isnan(array).any(),
                'nan_count': np.isnan(array).sum(),
                'min_value': np.nanmin(array),
                'max_value': np.nanmax(array),
                'mean_value': np.nanmean(array)
            }
        
        return validation_results

if __name__ == "__main__":
    print("TBR Optimized Calculations Module")
    print("TBR策略优化计算模块")
    print("=" * 60)
    print("\nFeatures (特性):")
    print("✓ Pre-computed rolling statistics for TBR strategy (TBR策略滚动统计量预计算)")
    print("✓ O(1) time complexity for signal detection (O(1)时间复杂度信号检测)")
    print("✓ Numpy arrays for fast data access (使用numpy数组快速数据访问)")
    print("✓ Memory-optimized float32 arrays (内存优化的float32数组)")
    print("✓ Support for 1-minute frequency data (支持1分钟频率数据)")
    
    print("\nPre-computed Statistics (预计算统计量):")
    print("- Close price rolling means (window_B, window_S)")
    print("- Taker buy volume/ratio rolling means")
    print("- Taker sell volume/ratio rolling means")
    print("- Taker buy bias and Bollinger bands")
    print("- Price bias and exit Bollinger bands")
    
    print(f"\nExpected Performance Gain (预期性能提升):")
    print("- Time complexity: O(n²) → O(n)")
    print("- Execution time: 50-90% reduction")
    print("- Memory usage: Significantly optimized")
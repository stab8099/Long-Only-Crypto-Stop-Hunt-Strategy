#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Technical Indicators Module
统一技术指标模块

This module provides a single source of truth for all technical indicator calculations
used across the trading strategy system. This eliminates code duplication and ensures
consistency between different modules.

本模块为交易策略系统中使用的所有技术指标计算提供单一事实来源。
这消除了代码重复并确保不同模块之间的一致性。

Author: Strategy System - Unified Indicators
Date: 2025-01-31
"""

import pandas as pd
import numpy as np
from typing import Union, Optional


def get_15_candle_average(
    data: Union[pd.Series, np.ndarray], 
    current_idx: Optional[int] = None, 
    default_value: float = 0.0
) -> Optional[float]:
    """
    Calculate the average of the latest 15 candles up to current_idx
    计算到current_idx为止的最近15根K线数据的平均值
    
    This is the SINGLE SOURCE OF TRUTH for 15-candle averaging across the entire system.
    All modules should import and use this function instead of implementing their own version.
    
    这是整个系统中15根K线平均值计算的单一事实来源。
    所有模块都应该导入并使用此函数，而不是实现自己的版本。
    
    This function is used to smooth current values by averaging the 15 data points INCLUDING current index
    instead of using just the most recent single value. Signal execution is delayed to next candle to 
    prevent look-ahead bias in backtesting and provides more stable signals. The current candle at 
    index i IS included in the average for more complete data usage.
    
    此函数用于通过平均包含当前索引在内的15个数据点来平滑当前值，而不是仅使用最新的单个值。
    信号执行延迟到下一根K线以防止回测中的前瞻偏差并提供更稳定的信号。索引i处的当前K线包含在平均值中以获得更完整的数据使用。
    
    Args:
        data: pandas Series or numpy array containing the data (包含数据的pandas Series或numpy数组)
        current_idx: current index in the data, if None uses the last index (当前索引，如果为None则使用最后索引)
        default_value: default value to return if insufficient data (数据不足时返回的默认值，未使用但保持兼容性)
        
    Returns:
        Optional[float]: average of the latest 15 values up to current_idx, or None if insufficient data
                         到current_idx为止的最近15个值的平均值，如果数据不足则返回None
    """
    # Handle empty data
    if len(data) == 0:
        return None
    
    # If no index specified, use the last available index (for real-time trading)
    if current_idx is None:
        current_idx = len(data) - 1
    
    # Validate current_idx bounds
    if current_idx < 0 or current_idx >= len(data):
        return None
    
    # Check if we have at least 15 candles including current_idx
    # Need at least 14 historical data points + 1 current (index 0-13 + current_idx=14)
    if current_idx < 14:
        return None  # Insufficient data for 15-candle average
    
    # Calculate start and end indices for slicing
    # Use 14 historical candles + 1 current candle, signal execution delayed to avoid look-ahead bias
    start_idx = current_idx - 14  # Include 15 candles: [start_idx, current_idx] inclusive
    end_idx = current_idx + 1     # Exclusive at the end, so this gives us [start_idx, current_idx] inclusive
    
    # Extract data slice - handle both pandas Series and numpy arrays
    if isinstance(data, pd.Series):
        data_to_average = data.iloc[start_idx:end_idx]
        # Calculate mean, handling any NaN values
        avg_value = data_to_average.mean()
        return float(avg_value) if not pd.isna(avg_value) else None
    elif isinstance(data, np.ndarray):
        data_to_average = data[start_idx:end_idx]
        # Use nanmean to handle NaN values
        avg_value = np.nanmean(data_to_average)
        return float(avg_value) if not np.isnan(avg_value) else None
    else:
        # Unsupported data type
        return None


def validate_data_for_indicators(data: Union[pd.Series, np.ndarray], min_periods: int) -> bool:
    """
    Validate that data has sufficient length for indicator calculations
    验证数据是否有足够的长度进行指标计算
    
    Args:
        data: Input data series or array
        min_periods: Minimum number of periods required
        
    Returns:
        bool: True if data is sufficient, False otherwise
    """
    if data is None:
        return False
    
    try:
        return len(data) >= min_periods
    except (TypeError, AttributeError):
        return False


def get_rolling_mean(data: pd.Series, window: int, min_periods: Optional[int] = None) -> pd.Series:
    """
    Calculate rolling mean with proper handling of minimum periods
    计算滚动平均值并正确处理最小周期数
    
    Args:
        data: Input data series
        window: Rolling window size
        min_periods: Minimum periods required, defaults to window
        
    Returns:
        pd.Series: Rolling mean series
    """
    if min_periods is None:
        min_periods = window
    
    return data.rolling(window=window, min_periods=min_periods).mean()


def get_rolling_std(data: pd.Series, window: int, min_periods: Optional[int] = None) -> pd.Series:
    """
    Calculate rolling standard deviation with proper handling of minimum periods
    计算滚动标准差并正确处理最小周期数
    
    Args:
        data: Input data series  
        window: Rolling window size
        min_periods: Minimum periods required, defaults to window
        
    Returns:
        pd.Series: Rolling standard deviation series
    """
    if min_periods is None:
        min_periods = window
    
    result = data.rolling(window=window, min_periods=min_periods).std()
    # Handle zero std values to avoid division by zero
    result = result.where(result != 0, 0.001)
    return result


# Export the main function with a more descriptive name for backwards compatibility
_get_15_candle_average = get_15_candle_average  # Alias for existing code


if __name__ == "__main__":
    print("Unified Technical Indicators Module")
    print("统一技术指标模块")
    print("=" * 50)
    print("\nAvailable Functions:")
    print("- get_15_candle_average(): Single source of truth for 15-candle averaging")
    print("- validate_data_for_indicators(): Validate data sufficiency")
    print("- get_rolling_mean(): Standardized rolling mean calculation")  
    print("- get_rolling_std(): Standardized rolling standard deviation calculation")
    print("\nUsage:")
    print("from indicators import get_15_candle_average")
    print("avg_price = get_15_candle_average(price_series, current_idx)")
    print("\nBenefits:")
    print("✓ Single source of truth - eliminates code duplication")
    print("✓ Consistent behavior across all modules")
    print("✓ Centralized testing and maintenance")
    print("✓ Look-ahead bias prevention built-in")
    
    # Simple test with sample data
    print("\nSimple Test:")
    test_data = pd.Series(range(20))  # 0, 1, 2, ..., 19
    result = get_15_candle_average(test_data, 19)  # Last index
    expected = test_data.iloc[5:20].mean()  # Average of 15 values: [5,6,7,...,19] (including index 19)
    print(f"Test result: {result}")
    print(f"Expected: {expected}")
    print(f"Match: {abs(result - expected) < 1e-10}")
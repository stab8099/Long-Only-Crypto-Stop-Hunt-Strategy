#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stop Hunt Strategy - Entry Signal Detection Module (1-minute frequency)
Extracted entry signal related code from the complete strategy

Core Strategy Features:
1. Data frequency: 1 minute
2. Strategy executes every minute
3. Small period: recent 5 days, big period: 5-65 days history
4. Implements "one position at a time" rule - only detect entry signals when no position
5. Long condition 2: current_price >= 0.98 * low_S + 0.02 * low_B
6. Short condition 2: current_price <= 1.02 * high_B - 0.02 * high_S
7. Volume comparison: recent 720 minutes (12h) vs previous 720 minutes
8. CVD smooth window: 720 minutes (12 hours)
9. Taker ratio thresholds: long 0.53, short 0.47

Important Notes:
- All input data (df) is 1-minute frequency
- df contains complete historical data, functions slice internally as needed
- Small period window: recent 5 days (7200x1m periods)
- Big period window: 5-65 days (7200th-93600th periods)
- This module focuses on entry signal detection only, no position management or exit logic
"""

import pandas as pd

# =============================================================================
# CENTRALIZED CONDITION CALCULATION FUNCTIONS (1-minute frequency)
# =============================================================================

def _calculate_condition1_long(df: pd.DataFrame) -> tuple:
    """
    Centralized calculation for Long Condition 1: Small period low < big period low (1m frequency)
    
    Returns:
        tuple: (condition_satisfied: bool, low_S: float, low_B: float, recent_S: DataFrame, historical_B: DataFrame)
    """
    small_period_days = 5
    big_period_start = 5
    big_period_end = 65
    small_bars_needed = small_period_days * 1440  # 1440 minutes per day
    big_bars_needed = big_period_end * 1440
    
    if len(df) < big_bars_needed:
        return False, 0, 0, pd.DataFrame(), pd.DataFrame()
    
    # Calculate data slices for 1-minute frequency
    recent_S = df.iloc[-small_bars_needed:]  # Recent 5 days small period data
    historical_B = df.iloc[-(big_period_end*1440):-(big_period_start*1440)]  # 5D-65D big period data
    
    # Calculate condition values
    low_S = recent_S['low'].min()
    low_B = historical_B['low'].min()
    condition_satisfied = low_S < low_B
    
    return condition_satisfied, low_S, low_B, recent_S, historical_B

def _calculate_condition2_long(df: pd.DataFrame, low_S: float, low_B: float) -> tuple:
    """
    Centralized calculation for Long Condition 2: Price reversal from small period low (1m frequency)
    
    Returns:
        tuple: (condition_satisfied: bool, current_price: float, threshold_price: float)
    """
    current_price = df['close'].iloc[-1]
    threshold_price = 0.98 * low_S + 0.02 * low_B
    condition_satisfied = current_price >= threshold_price
    
    return condition_satisfied, current_price, threshold_price

def _calculate_condition3_long(df: pd.DataFrame, params: dict) -> tuple:
    """
    Centralized calculation for Long Condition 3: Volume surge (1m frequency)
    Recent 720 minutes (12h) vs previous 720 minutes
    
    Returns:
        tuple: (condition_satisfied: bool, recent_volume_sum: float, prev_volume_sum: float, volume_ratio: float)
    """
    if len(df) < 1440:  # Need at least 24 hours of data
        return False, 0, 0, 0
    
    recent_volume_sum = df['volume'].iloc[-720:].sum()  # Recent 720 minutes (12 hours)
    prev_volume_sum = df['volume'].iloc[-1440:-720].sum()  # Previous 720 minutes
    volume_multiplier = params.get('volume_multiplier', 1.3)
    volume_ratio = recent_volume_sum / prev_volume_sum if prev_volume_sum > 0 else 0
    condition_satisfied = recent_volume_sum > prev_volume_sum * volume_multiplier
    
    return condition_satisfied, recent_volume_sum, prev_volume_sum, volume_ratio

def _calculate_condition4_long(df: pd.DataFrame, params: dict) -> tuple:
    """
    Centralized calculation for Long Condition 4: High taker buy ratio (1m frequency)
    Uses 480 minutes (8 hours) volume window
    
    Returns:
        tuple: (condition_satisfied: bool, taker_buy_ratio: float, current_volume: float, taker_buy_volume: float)
    """
    if len(df) < 960:  # Need at least 16 hours of data
        return False, 0, 0, 0
    
    current_volume = df['volume'].iloc[-480:].sum()  # Recent 480 minutes (8 hours)
    taker_buy_volume = df['taker_buy_volume'].iloc[-480:].sum()
    taker_buy_ratio_threshold = params.get('taker_buy_ratio_threshold', 0.51)
    taker_buy_ratio = (taker_buy_volume / current_volume) if current_volume > 0 else 0
    condition_satisfied = taker_buy_ratio >= taker_buy_ratio_threshold
    
    return condition_satisfied, taker_buy_ratio, current_volume, taker_buy_volume

def _calculate_condition5_long(df: pd.DataFrame, params: dict, recent_S: pd.DataFrame, historical_B: pd.DataFrame) -> tuple:
    """
    Centralized calculation for Long Condition 5: CVD divergence analysis (1m frequency)
    Uses 720 minutes (12 hours) smooth window
    
    Returns:
        tuple: (condition_satisfied: bool, avg_cvd_at_low_B: float, avg_cvd_at_low_S: float, 
                low_B_idx: str, low_S_idx: str, divergence_values: dict)
    """
    try:
        cvd_smooth_window = params.get('cvd_smooth_window', 720)  # 720 minutes = 12 hours
        divergence_coefficient = params.get('divergence_coefficient', 0.8)
        
        # Find big period low time and value
        low_B_idx = historical_B['low'].idxmin()
        low_B = historical_B['low'].min()
        
        # Find small period low time and value
        low_S_idx = recent_S['low'].idxmin()
        low_S = recent_S['low'].min()
        
        # Ensure prices are valid for calculation
        if low_B <= 0:
            return False, 0, 0, "", "", {}
        
        # CVD at big period low (average over smooth window)
        low_B_pos = df.index.get_loc(low_B_idx)
        if low_B_pos < cvd_smooth_window:
            return False, 0, 0, "", "", {}
        
        cvd_window_B = df['cvd'].iloc[low_B_pos - cvd_smooth_window + 1 : low_B_pos + 1]
        avg_cvd_at_low_B = cvd_window_B.mean()
        
        # CVD at small period low (average over smooth window)
        low_S_pos = df.index.get_loc(low_S_idx)
        if low_S_pos < cvd_smooth_window:
            return False, 0, 0, "", "", {}
        
        cvd_window_S = df['cvd'].iloc[low_S_pos - cvd_smooth_window + 1 : low_S_pos + 1]
        avg_cvd_at_low_S = cvd_window_S.mean()
        
        # Calculate divergence condition
        if avg_cvd_at_low_S >= avg_cvd_at_low_B:
            # CVD has risen (absolute divergence) - condition met
            condition_satisfied = True
            divergence_values = {
                'cvd_drop_ratio': 0,
                'price_drop_ratio': (low_B - low_S) / low_B,
                'divergence_type': 'absolute_divergence'
            }
        else:
            # Calculate relative divergence
            if avg_cvd_at_low_B == 0:
                return False, 0, 0, "", "", {}
            
            cvd_drop_ratio = (avg_cvd_at_low_B - avg_cvd_at_low_S) / avg_cvd_at_low_B
            price_drop_ratio = (low_B - low_S) / low_B
            condition_satisfied = cvd_drop_ratio < divergence_coefficient * price_drop_ratio
            
            divergence_values = {
                'cvd_drop_ratio': cvd_drop_ratio,
                'price_drop_ratio': price_drop_ratio,
                'divergence_type': 'relative_divergence'
            }
        
        return condition_satisfied, avg_cvd_at_low_B, avg_cvd_at_low_S, str(low_B_idx), str(low_S_idx), divergence_values
        
    except (KeyError, IndexError, ZeroDivisionError):
        return False, 0, 0, "", "", {}

def _calculate_condition1_short(df: pd.DataFrame) -> tuple:
    """
    Centralized calculation for Short Condition 1: Small period high > big period high (1m frequency)
    
    Returns:
        tuple: (condition_satisfied: bool, high_S: float, high_B: float, recent_S: DataFrame, historical_B: DataFrame)
    """
    small_period_days = 5
    big_period_end = 65
    small_bars_needed = small_period_days * 1440  # 1440 minutes per day
    big_bars_needed = big_period_end * 1440
    
    if len(df) < big_bars_needed:
        return False, 0, 0, pd.DataFrame(), pd.DataFrame()
    
    # Calculate data slices for 1-minute frequency
    recent_S = df.iloc[-small_bars_needed:]  # Recent 5 days small period data
    historical_B = df.iloc[-big_bars_needed:-small_bars_needed]  # 5D-65D big period data
    
    # Calculate condition values
    high_S = recent_S['high'].max()
    high_B = historical_B['high'].max()
    condition_satisfied = high_S > high_B
    
    return condition_satisfied, high_S, high_B, recent_S, historical_B

def _calculate_condition2_short(df: pd.DataFrame, high_S: float, high_B: float) -> tuple:
    """
    Centralized calculation for Short Condition 2: Price reversal from small period high (1m frequency)
    
    Returns:
        tuple: (condition_satisfied: bool, current_price: float, threshold_price: float)
    """
    current_price = df['close'].iloc[-1]
    threshold_price = 1.02 * high_B - 0.02 * high_S
    condition_satisfied = current_price <= threshold_price
    
    return condition_satisfied, current_price, threshold_price

def _calculate_condition3_short(df: pd.DataFrame, params: dict) -> tuple:
    """
    Centralized calculation for Short Condition 3: Volume surge (1m frequency - same as long)
    Recent 720 minutes (12h) vs previous 720 minutes
    
    Returns:
        tuple: (condition_satisfied: bool, recent_volume_sum: float, prev_volume_sum: float, volume_ratio: float)
    """
    if len(df) < 1440:  # Need at least 24 hours of data
        return False, 0, 0, 0
    
    recent_volume_sum = df['volume'].iloc[-720:].sum()  # Recent 720 minutes (12 hours)
    prev_volume_sum = df['volume'].iloc[-1440:-720].sum()  # Previous 720 minutes
    volume_multiplier = params.get('volume_multiplier', 1.3)
    volume_ratio = recent_volume_sum / prev_volume_sum if prev_volume_sum > 0 else 0
    condition_satisfied = recent_volume_sum > prev_volume_sum * volume_multiplier
    
    return condition_satisfied, recent_volume_sum, prev_volume_sum, volume_ratio

def _calculate_condition4_short(df: pd.DataFrame, params: dict) -> tuple:
    """
    Centralized calculation for Short Condition 4: High taker sell ratio (1m frequency)
    Uses 480 minutes (8 hours) volume window
    
    Returns:
        tuple: (condition_satisfied: bool, taker_sell_ratio: float, current_volume: float, taker_sell_volume: float)
    """
    if len(df) < 960:  # Need at least 16 hours of data
        return False, 0, 0, 0
    
    current_volume = df['volume'].iloc[-480:].sum()  # Recent 480 minutes (8 hours)
    taker_sell_volume = df['taker_sell_volume'].iloc[-480:].sum()
    taker_sell_ratio_threshold = params.get('taker_sell_ratio_threshold', 0.51)
    taker_sell_ratio = (taker_sell_volume / current_volume) if current_volume > 0 else 0
    condition_satisfied = taker_sell_ratio >= taker_sell_ratio_threshold
    
    return condition_satisfied, taker_sell_ratio, current_volume, taker_sell_volume

def _calculate_condition5_short(df: pd.DataFrame, params: dict, recent_S: pd.DataFrame, historical_B: pd.DataFrame) -> tuple:
    """
    Centralized calculation for Short Condition 5: CVD divergence analysis for shorts (1m frequency)
    Uses 720 minutes (12 hours) smooth window
    
    Returns:
        tuple: (condition_satisfied: bool, avg_cvd_at_high_B: float, avg_cvd_at_high_S: float, 
                high_B_idx: str, high_S_idx: str, divergence_values: dict)
    """
    try:
        cvd_smooth_window = params.get('cvd_smooth_window', 720)  # 720 minutes = 12 hours
        divergence_coefficient = params.get('divergence_coefficient', 0.8)
        
        # Find big period high time and value
        high_B_idx = historical_B['high'].idxmax()
        high_B = historical_B['high'].max()
        
        # Find small period high time and value
        high_S_idx = recent_S['high'].idxmax()
        high_S = recent_S['high'].max()
        
        # Ensure prices are valid for calculation
        if high_B <= 0:
            return False, 0, 0, "", "", {}
        
        # CVD at big period high (average over smooth window)
        high_B_pos = df.index.get_loc(high_B_idx)
        if high_B_pos < cvd_smooth_window:
            return False, 0, 0, "", "", {}
        
        cvd_window_B = df['cvd'].iloc[high_B_pos - cvd_smooth_window + 1 : high_B_pos + 1]
        avg_cvd_at_high_B = cvd_window_B.mean()
        
        # CVD at small period high (average over smooth window)
        high_S_pos = df.index.get_loc(high_S_idx)
        if high_S_pos < cvd_smooth_window:
            return False, 0, 0, "", "", {}
        
        cvd_window_S = df['cvd'].iloc[high_S_pos - cvd_smooth_window + 1 : high_S_pos + 1]
        avg_cvd_at_high_S = cvd_window_S.mean()
        
        # Calculate divergence condition for shorts
        if avg_cvd_at_high_S <= avg_cvd_at_high_B:
            # CVD has fallen (absolute bearish divergence) - condition met
            condition_satisfied = True
            divergence_values = {
                'cvd_rise_ratio': 0,
                'price_rise_ratio': (high_S - high_B) / high_B,
                'divergence_type': 'absolute_divergence'
            }
        else:
            # Calculate relative divergence
            if avg_cvd_at_high_B == 0:
                return False, 0, 0, "", "", {}
            
            cvd_rise_ratio = (avg_cvd_at_high_S - avg_cvd_at_high_B) / avg_cvd_at_high_B
            price_rise_ratio = (high_S - high_B) / high_B
            condition_satisfied = cvd_rise_ratio < divergence_coefficient * price_rise_ratio
            
            divergence_values = {
                'cvd_rise_ratio': cvd_rise_ratio,
                'price_rise_ratio': price_rise_ratio,
                'divergence_type': 'relative_divergence'
            }
        
        return condition_satisfied, avg_cvd_at_high_B, avg_cvd_at_high_S, str(high_B_idx), str(high_S_idx), divergence_values
        
    except (KeyError, IndexError, ZeroDivisionError):
        return False, 0, 0, "", "", {}

def check_long_entry_conditions(df: pd.DataFrame, params: dict) -> bool:
    """
    Check long entry conditions using 1-minute frequency data
    
    Entry Conditions:
    1. Small period low (recent 5D) < big period low (5D-65D)
    2. Small period close price shows reversal from small period low
    3. Volume surge (recent 720 minutes vs previous 720 minutes)
    4. High taker buy ratio in small period volume
    5. Price made new low but CVD didn't make new low vs big period
    
    Args:
        df: 1-minute frequency complete historical data, must contain:
            - open, high, low, close: OHLC price data
            - volume: trading volume
            - taker_buy_volume: active buy volume
            - cvd: cumulative volume delta
        params: strategy parameters:
            - volume_multiplier (float): volume multiplier threshold, default 1.5
            - taker_buy_ratio_threshold (float): taker buy ratio threshold, default 0.53
            - cvd_smooth_window (int): CVD smooth window, default 720 (12 hours)
        
    Returns:
        bool: whether long entry conditions are satisfied
    """
    try:
        # Use centralized condition calculation functions
        condition1, low_S, low_B, recent_S, historical_B = _calculate_condition1_long(df)
        if not condition1:
            return False
        
        condition2, current_price, threshold_price = _calculate_condition2_long(df, low_S, low_B)
        if not condition2:
            return False
        
        condition3, recent_vol, prev_vol, vol_ratio = _calculate_condition3_long(df, params)
        if not condition3:
            return False
        
        condition4, taker_ratio, curr_vol, taker_vol = _calculate_condition4_long(df, params)
        if not condition4:
            return False
        
        condition5, cvd_B, cvd_S, idx_B, idx_S, div_vals = _calculate_condition5_long(df, params, recent_S, historical_B)
        if not condition5:
            return False

        # All conditions satisfied
        return True
        
    except Exception:
        return False

def check_short_entry_conditions(df: pd.DataFrame, params: dict) -> bool:
    """
    Check short entry conditions using 1-minute frequency data
    
    Entry Conditions:
    1. Small period high (recent 5D) > big period high (5D-65D)
    2. Small period close price shows reversal from small period high
    3. Volume surge (recent 720 minutes vs previous 720 minutes)
    4. High taker sell ratio in small period volume
    5. Price made new high but CVD didn't make new high vs big period
    
    Args:
        df: 1-minute frequency complete historical data, must contain:
            - open, high, low, close: OHLC price data
            - volume: trading volume
            - taker_buy_volume: active buy volume (used to calculate sell volume)
            - cvd: cumulative volume delta
        params: strategy parameters:
            - volume_multiplier (float): volume multiplier threshold, default 1.5
            - taker_sell_ratio_threshold (float): taker sell ratio threshold, default 0.47
            - cvd_smooth_window (int): CVD smooth window, default 720 (12 hours)
        
    Returns:
        bool: whether short entry conditions are satisfied
    """
    try:
        # Use centralized condition calculation functions
        condition1, high_S, high_B, recent_S, historical_B = _calculate_condition1_short(df)
        if not condition1:
            return False
        
        condition2, current_price, threshold_price = _calculate_condition2_short(df, high_S, high_B)
        if not condition2:
            return False
        
        condition3, recent_vol, prev_vol, vol_ratio = _calculate_condition3_short(df, params)
        if not condition3:
            return False
        
        condition4, taker_ratio, curr_vol, taker_vol = _calculate_condition4_short(df, params)
        if not condition4:
            return False
        
        condition5, cvd_B, cvd_S, idx_B, idx_S, div_vals = _calculate_condition5_short(df, params, recent_S, historical_B)
        if not condition5:
            return False

        # All conditions satisfied
        return True
        
    except Exception:
        return False

def get_detailed_long_params(df: pd.DataFrame, params: dict) -> dict:
    """
    Extract detailed parameter values for long entry signals
    
    Args:
        df: 1-minute frequency complete historical data
        params: strategy parameter dictionary
        
    Returns:
        dict: detailed parameter values
    """
    try:
        # Use centralized condition calculation functions to get all parameters
        condition1, low_S, low_B, recent_S, historical_B = _calculate_condition1_long(df)
        condition2, current_price, threshold_price = _calculate_condition2_long(df, low_S, low_B)
        condition3, recent_volume_sum, prev_volume_sum, volume_ratio = _calculate_condition3_long(df, params)
        condition4, taker_buy_ratio, current_volume_4, taker_buy_volume = _calculate_condition4_long(df, params)
        condition5, avg_cvd_at_low_B, avg_cvd_at_low_S, low_B_idx, low_S_idx, divergence_values = _calculate_condition5_long(df, params, recent_S, historical_B)
        
        # Calculate taker sell ratio for completeness (using same volume window as taker buy - 480 minutes)
        if len(df) >= 960:
            current_volume_sell = df['volume'].iloc[-480:].sum()  # Recent 480 minutes (8 hours)
            taker_sell_volume = df['taker_sell_volume'].iloc[-480:].sum() if 'taker_sell_volume' in df.columns else (current_volume_sell - df['taker_buy_volume'].iloc[-480:].sum())
            taker_sell_ratio = taker_sell_volume / current_volume_sell if current_volume_sell > 0 else 0
        else:
            taker_sell_ratio = 0
        
        # For long signals, set high values to 0 as they're not used
        high_S = 0
        high_B = 0
        high_B_idx = ""
        high_S_idx = ""
        avg_cvd_at_high_B = 0
        avg_cvd_at_high_S = 0
        
        return {
            'low_S': low_S,
            'low_B': low_B,
            'threshold_price': threshold_price,
            'recent_volume_sum': recent_volume_sum,
            'prev_volume_sum': prev_volume_sum,
            'recent_volume_sum/prev_volume_sum': volume_ratio,
            'taker_buy_volume/current_volume': taker_buy_ratio,
            'taker_sell_volume/current_volume': taker_sell_ratio,
            'low_B_idx': low_B_idx,
            'low_S_idx': low_S_idx,
            'avg_cvd_at_low_B': avg_cvd_at_low_B,
            'avg_cvd_at_low_S': avg_cvd_at_low_S,
            'high_S': high_S,
            'high_B': high_B,
            'high_B_idx': high_B_idx,
            'high_S_idx': high_S_idx,
            'avg_cvd_at_high_B': avg_cvd_at_high_B,
            'avg_cvd_at_high_S': avg_cvd_at_high_S
        }
        
    except Exception as e:
        # Return empty values if calculation fails
        return {
            'low_S': 0, 'low_B': 0, 'threshold_price': 0,
            'recent_volume_sum': 0, 'prev_volume_sum': 0, 'recent_volume_sum/prev_volume_sum': 0,
            'taker_buy_volume/current_volume': 0, 'taker_sell_volume/current_volume': 0,
            'low_B_idx': "", 'low_S_idx': "", 'avg_cvd_at_low_B': 0, 'avg_cvd_at_low_S': 0,
            'high_S': 0, 'high_B': 0, 'high_B_idx': "", 'high_S_idx': "",
            'avg_cvd_at_high_B': 0, 'avg_cvd_at_high_S': 0
        }

def get_detailed_short_params(df: pd.DataFrame, params: dict) -> dict:
    """
    Extract detailed parameter values for short entry signals
    
    Args:
        df: 1-minute frequency complete historical data  
        params: strategy parameter dictionary
        
    Returns:
        dict: detailed parameter values
    """
    try:
        # Use centralized condition calculation functions to get all parameters
        condition1, high_S, high_B, recent_S, historical_B = _calculate_condition1_short(df)
        condition2, current_price, threshold_price = _calculate_condition2_short(df, high_S, high_B)
        condition3, recent_volume_sum, prev_volume_sum, volume_ratio = _calculate_condition3_short(df, params)
        condition4, taker_sell_ratio, current_volume_4, taker_sell_volume = _calculate_condition4_short(df, params)
        condition5, avg_cvd_at_high_B, avg_cvd_at_high_S, high_B_idx, high_S_idx, divergence_values = _calculate_condition5_short(df, params, recent_S, historical_B)
        
        # Calculate taker buy ratio for completeness (using same volume window as taker sell - 480 minutes)
        if len(df) >= 960:
            current_volume_buy = df['volume'].iloc[-480:].sum()  # Recent 480 minutes (8 hours)
            taker_buy_volume = df['taker_buy_volume'].iloc[-480:].sum()
            taker_buy_ratio = taker_buy_volume / current_volume_buy if current_volume_buy > 0 else 0
        else:
            taker_buy_ratio = 0
        
        # For short signals, set low values to 0 as they're not used
        low_S = 0
        low_B = 0
        low_B_idx = ""
        low_S_idx = ""
        avg_cvd_at_low_B = 0
        avg_cvd_at_low_S = 0
        
        return {
            'low_S': low_S,
            'low_B': low_B,
            'threshold_price': threshold_price,
            'recent_volume_sum': recent_volume_sum,
            'prev_volume_sum': prev_volume_sum,
            'recent_volume_sum/prev_volume_sum': volume_ratio,
            'taker_buy_volume/current_volume': taker_buy_ratio,
            'taker_sell_volume/current_volume': taker_sell_ratio,
            'low_B_idx': low_B_idx,
            'low_S_idx': low_S_idx,
            'avg_cvd_at_low_B': avg_cvd_at_low_B,
            'avg_cvd_at_low_S': avg_cvd_at_low_S,
            'high_S': high_S,
            'high_B': high_B,
            'high_B_idx': high_B_idx,
            'high_S_idx': high_S_idx,
            'avg_cvd_at_high_B': avg_cvd_at_high_B,
            'avg_cvd_at_high_S': avg_cvd_at_high_S
        }
        
    except Exception as e:
        # Return empty values if calculation fails
        return {
            'low_S': 0, 'low_B': 0, 'threshold_price': 0,
            'recent_volume_sum': 0, 'prev_volume_sum': 0, 'recent_volume_sum/prev_volume_sum': 0,
            'taker_buy_volume/current_volume': 0, 'taker_sell_volume/current_volume': 0,
            'low_B_idx': "", 'low_S_idx': "", 'avg_cvd_at_low_B': 0, 'avg_cvd_at_low_S': 0,
            'high_S': 0, 'high_B': 0, 'high_B_idx': "", 'high_S_idx': "",
            'avg_cvd_at_high_B': 0, 'avg_cvd_at_high_S': 0
        }

def detect_entry_signals(df: pd.DataFrame, params: dict) -> dict:
    """
    Main function for detecting entry signals - implements "one position at a time" rule
    
    This function focuses on entry signal detection without position management.
    In actual trading, call this function only when no position is held.
    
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
        'current_price': df['close'].iloc[-1] if len(df) > 0 else 0.0,
        'signal_strength': {
            'long_conditions': {},
            'short_conditions': {}
        },
        'detailed_params': {}
    }
    
    # Check if sufficient data available
    min_bars_needed = 65 * 1440  # 65 days * 1440x1m periods = 93600 periods
    if len(df) < min_bars_needed:
        return result
    
    # Check long entry conditions
    long_signal = check_long_entry_conditions(df, params)
    if long_signal:
        result['long_signal'] = True
        result['entry_reason'] = 'long'
        # Get detailed parameters for long signal
        result['detailed_params'] = get_detailed_long_params(df, params)
    
    # Check short entry conditions (only when no long signal, implements "one position at a time")
    elif check_short_entry_conditions(df, params):
        result['short_signal'] = True
        result['entry_reason'] = 'short'
        # Get detailed parameters for short signal
        result['detailed_params'] = get_detailed_short_params(df, params)
    
    return result

def get_entry_signal_details(df: pd.DataFrame, params: dict) -> dict:
    """
    Get detailed entry signal information for analysis and debugging
    
    Args:
        df: 1-minute frequency complete historical data
        params: strategy parameter dictionary
        
    Returns:
        dict: detailed signal analysis results
    """
    
    details = {
        'data_length': len(df),
        'current_price': df['close'].iloc[-1] if len(df) > 0 else 0.0,
        'long_analysis': {},
        'short_analysis': {},
        'data_requirements': {
            'min_bars_needed': 65 * 1440,
            'has_sufficient_data': len(df) >= 65 * 1440
        }
    }
    
    if len(df) < 65 * 1440:
        details['error'] = 'Insufficient data for analysis'
        return details
    
    # Analyze long conditions using centralized functions
    try:
        # Get all long condition results using centralized functions
        condition1, low_S, low_B, recent_S, historical_B = _calculate_condition1_long(df)
        condition2, current_price, threshold_price = _calculate_condition2_long(df, low_S, low_B)
        condition3, recent_vol, prev_vol, vol_ratio = _calculate_condition3_long(df, params)
        condition4, taker_buy_ratio, curr_vol, taker_buy_vol = _calculate_condition4_long(df, params)
        condition5, cvd_B, cvd_S, idx_B, idx_S, div_vals = _calculate_condition5_long(df, params, recent_S, historical_B)
        
        details['long_analysis'] = {
            'condition1': {
                'description': 'Small period low < big period low (1m frequency)',
                'low_S': low_S,
                'low_B': low_B,
                'satisfied': condition1
            },
            'condition2': {
                'description': 'Price reversal from small period low (1m frequency)',
                'current_price': current_price,
                'threshold_price': threshold_price,
                'satisfied': condition2
            },
            'condition3': {
                'description': 'Volume surge (720min vs 720min, 1m frequency)',
                'recent_volume': recent_vol,
                'prev_volume': prev_vol,
                'volume_ratio': vol_ratio,
                'volume_multiplier': params.get('volume_multiplier', 1.3),
                'satisfied': condition3
            },
            'condition4': {
                'description': 'High taker buy ratio (480min window, 1m frequency)',
                'taker_buy_ratio': taker_buy_ratio,
                'threshold': params.get('taker_buy_ratio_threshold', 0.51),
                'satisfied': condition4
            },
            'condition5': {
                'description': 'CVD divergence analysis (720min smooth, 1m frequency)',
                'avg_cvd_at_low_B': cvd_B,
                'avg_cvd_at_low_S': cvd_S,
                'low_B_idx': idx_B,
                'low_S_idx': idx_S,
                'divergence_values': div_vals,
                'satisfied': condition5
            },
            'overall_satisfied': condition1 and condition2 and condition3 and condition4 and condition5
        }
        
    except Exception as e:
        details['long_analysis']['error'] = str(e)
    
    # Analyze short conditions using centralized functions
    try:
        # Get all short condition results using centralized functions
        condition1, high_S, high_B, recent_S, historical_B = _calculate_condition1_short(df)
        condition2, current_price, threshold_price = _calculate_condition2_short(df, high_S, high_B)
        condition3, recent_vol, prev_vol, vol_ratio = _calculate_condition3_short(df, params)
        condition4, taker_sell_ratio, curr_vol, taker_sell_vol = _calculate_condition4_short(df, params)
        condition5, cvd_B, cvd_S, idx_B, idx_S, div_vals = _calculate_condition5_short(df, params, recent_S, historical_B)
        
        details['short_analysis'] = {
            'condition1': {
                'description': 'Small period high > big period high (1m frequency)',
                'high_S': high_S,
                'high_B': high_B,
                'satisfied': condition1
            },
            'condition2': {
                'description': 'Price reversal from small period high (1m frequency)',
                'current_price': current_price,
                'threshold_price': threshold_price,
                'satisfied': condition2
            },
            'condition3': {
                'description': 'Volume surge (720min vs 720min, 1m frequency)',
                'recent_volume': recent_vol,
                'prev_volume': prev_vol,
                'volume_ratio': vol_ratio,
                'volume_multiplier': params.get('volume_multiplier', 1.3),
                'satisfied': condition3
            },
            'condition4': {
                'description': 'High taker sell ratio (480min window, 1m frequency)',
                'taker_sell_ratio': taker_sell_ratio,
                'threshold': params.get('taker_sell_ratio_threshold', 0.51),
                'satisfied': condition4
            },
            'condition5': {
                'description': 'CVD divergence analysis (720min smooth, 1m frequency)',
                'avg_cvd_at_high_B': cvd_B,
                'avg_cvd_at_high_S': cvd_S,
                'high_B_idx': idx_B,
                'high_S_idx': idx_S,
                'divergence_values': div_vals,
                'satisfied': condition5
            },
            'overall_satisfied': condition1 and condition2 and condition3 and condition4 and condition5
        }
        
    except Exception as e:
        details['short_analysis']['error'] = str(e)
    
    return details

if __name__ == "__main__":
    print("Stop Hunt Strategy - Entry Signal Detection Module (1-minute frequency)")
    print("=" * 70)
    print("\nFeatures:")
    print(" Entry signal detection extracted from complete strategy")
    print(" Implements 'one position at a time' rule")
    print(" Data frequency: 1 minute")
    print(" Small period: recent 5 days (7200x1m periods)")
    print(" Big period: 5-65 days (7200th-93600th periods)")
    print(" Long conditions: 5 conditions must all be satisfied")
    print(" Short conditions: 5 conditions must all be satisfied")
    
    print("\nRequired data columns:")
    print("- open, high, low, close: OHLC price data")
    print("- volume: trading volume")
    print("- taker_buy_volume: active buy volume")
    print("- cvd: cumulative volume delta")
    
    print("\nRecommended parameter settings:")
    params_example = {
        'volume_multiplier': 1.5,
        'taker_buy_ratio_threshold': 0.53,
        'taker_sell_ratio_threshold': 0.47,
        'cvd_smooth_window': 720,  # 720 minutes = 12 hours
    }
    
    for key, value in params_example.items():
        print(f"- {key}: {value}")
    
    print("\nData requirements:")
    print("- Minimum data needed: 93600 minutes (65 days)")
    print("- Volume comparison: Recent 720 minutes vs previous 720 minutes")
    print("- Taker ratio calculation: Recent 480 minutes (8 hours)")
    print("- CVD smooth window: 720 minutes (12 hours)")
    
    print("\nUsage examples:")
    print("# Detect entry signals")
    print("signals = detect_entry_signals(df, params)")
    print("if signals['long_signal']:")
    print("    print('Long entry signal detected')")
    print("elif signals['short_signal']:")
    print("    print('Short entry signal detected')")
    print("")
    print("# Get detailed analysis")
    print("details = get_entry_signal_details(df, params)")
    print("print(details['long_analysis'])")
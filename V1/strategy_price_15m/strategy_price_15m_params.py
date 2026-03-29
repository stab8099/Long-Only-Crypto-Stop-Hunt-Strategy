#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Price Breakthrough Strategy Parameters Configuration
价格突破策略参数配置文件

This module contains all configurable parameters for the price breakthrough strategy.
本模块包含价格突破策略的所有可配置参数。

Parameter Categories (参数分类):
1. window_B: Big period window in minutes (大周期窗口，单位：分钟)
2. window_S: Small period window in minutes (小周期窗口，单位：分钟)
3. crit: Bollinger band multiplier (布林带标准差倍数)

Usage (使用方法):
    from strategy_price_1m_params import get_param_options, validate_params
    
    # Get all parameter options
    options = get_param_options()
    
    # Create custom parameters from available options
    params = {'window_B': 1440, 'window_S': 60, 'crit': 1.0}
    
    # Validate parameters
    is_valid, errors = validate_params(params)
"""

# =============================================================================
# PARAMETER OPTIONS (参数选项)
# =============================================================================

# Big period window options in minutes (大周期窗口选项，单位：分钟)
# Corrected to match strategy's short-term reversal design (修正为匹配策略的短期反转设计)
# [4320, 10080(7D), 20160(14D), 43200(30D), 86400(60D)]
WINDOW_B_OPTIONS = [20160, 43200, 86400, 129600, 259200]

# Small period window options in minutes (小周期窗口选项，单位：分钟)  
# Corrected to match strategy's reversal signal detection design (修正为匹配策略的反转信号检测设计)
# [240, 1440(1D), 4320(3D)]
WINDOW_S_OPTIONS = [1440, 4320, 10080, 20160, 43200, 86400, 129600]

# Bollinger band criteria options (布林带标准差倍数选项)
# Added multiple options for optimization as originally intended (添加多个选项用于优化，符合原始设计)
CRIT_OPTIONS = [1.0]

# All parameter options combined (所有参数选项组合)
PARAM_OPTIONS = {
    'window_B': WINDOW_B_OPTIONS,
    'window_S': WINDOW_S_OPTIONS,
    'crit': CRIT_OPTIONS
}

# No default parameters - all parameters must be explicitly provided
# 无默认参数 - 所有参数必须显式提供

# =============================================================================
# PARAMETER DESCRIPTIONS (参数说明)
# =============================================================================

PARAM_DESCRIPTIONS = {
    'window_B': {
        'name_en': 'Big Period Window',
        'name_zh': '大周期窗口',
        'unit': 'minutes',
        'unit_zh': '分钟',
        'description_en': 'Time window for trend analysis',
        'description_zh': '用于趋势分析的时间窗口',
        'time_mapping': {
            20160: '14 days (14天)',
            43200: '30 days (30天)',
            86400: '60 days (60天)',
            129600: '90 days (90天)'
        }
    },
    'window_S': {
        'name_en': 'Small Period Window',
        'name_zh': '小周期窗口',
        'unit': 'minutes',
        'unit_zh': '分钟',
        'description_en': 'Time window for reversal signal detection',
        'description_zh': '用于反转信号检测的时间窗口',
        'time_mapping': {
            1440: '1 day (1天)',
            4320: '3 days (3天)',
            10080: '7 days (7天)',
            20160: '14 days (14天)',
            43200: '30 days (30天)'
        }
    },
    'crit': {
        'name_en': 'Bollinger Band Multiplier',
        'name_zh': '布林带标准差倍数',
        'unit': 'multiplier',
        'unit_zh': '倍数',
        'description_en': 'Standard deviation multiplier for Bollinger bands',
        'description_zh': '布林带的标准差倍数'
    }
}

# =============================================================================
# PARAMETER ACCESS FUNCTIONS (参数访问函数)
# =============================================================================

def get_param_options():
    """
    Get all available parameter options
    获取所有可用的参数选项
    
    Returns:
        dict: Dictionary containing all parameter options
    """
    return PARAM_OPTIONS.copy()

# get_default_params() function removed - no default parameters
# 已移除get_default_params()函数 - 无默认参数

def get_param_descriptions():
    """
    Get parameter descriptions and mappings
    获取参数说明和映射关系
    
    Returns:
        dict: Dictionary containing parameter descriptions
    """
    return PARAM_DESCRIPTIONS.copy()

def get_window_B_options():
    """
    Get big period window options
    获取大周期窗口选项
    
    Returns:
        list: List of available window_B values in minutes
    """
    return WINDOW_B_OPTIONS.copy()

def get_window_S_options():
    """
    Get small period window options
    获取小周期窗口选项
    
    Returns:
        list: List of available window_S values in minutes
    """
    return WINDOW_S_OPTIONS.copy()

def get_crit_options():
    """
    Get Bollinger band criteria options
    获取布林带标准差倍数选项
    
    Returns:
        list: List of available crit values
    """
    return CRIT_OPTIONS.copy()

def validate_params(params):
    """
    Validate parameter values against available options
    验证参数值是否在可用选项范围内
    
    Args:
        params (dict): Parameter dictionary to validate
        
    Returns:
        tuple: (is_valid: bool, error_messages: list)
    """
    error_messages = []
    
    # Check for required parameters
    # 检查必需参数
    required_params = ['window_B', 'window_S', 'crit']
    for param in required_params:
        if param not in params:
            error_messages.append(f"Required parameter '{param}' is missing")
    
    # Check window_B
    if 'window_B' in params:
        if params['window_B'] not in WINDOW_B_OPTIONS:
            error_messages.append(
                f"window_B must be one of {WINDOW_B_OPTIONS}, "
                f"got {params['window_B']}"
            )
    
    # Check window_S
    if 'window_S' in params:
        if params['window_S'] not in WINDOW_S_OPTIONS:
            error_messages.append(
                f"window_S must be one of {WINDOW_S_OPTIONS}, "
                f"got {params['window_S']}"
            )
    
    # Check crit
    if 'crit' in params:
        if params['crit'] not in CRIT_OPTIONS:
            error_messages.append(
                f"crit must be one of {CRIT_OPTIONS}, "
                f"got {params['crit']}"
            )
    
    # Check logical constraints
    if 'window_B' in params and 'window_S' in params:
        if params['window_S'] >= params['window_B']:
            error_messages.append(
                f"window_S ({params['window_S']}) must be smaller than "
                f"window_B ({params['window_B']})"
            )
    
    is_valid = len(error_messages) == 0
    return is_valid, error_messages

def get_time_description(param_name, value):
    """
    Get human-readable time description for a parameter value
    获取参数值的可读时间描述
    
    Args:
        param_name (str): Parameter name ('window_B' or 'window_S')
        value (int): Parameter value in minutes
        
    Returns:
        str: Human-readable time description
    """
    if param_name in PARAM_DESCRIPTIONS:
        time_mapping = PARAM_DESCRIPTIONS[param_name].get('time_mapping', {})
        return time_mapping.get(value, f"{value} minutes ({value}分钟)")
    return f"{value} minutes ({value}分钟)"

if __name__ == "__main__":
    print("Price Breakthrough Strategy - Parameter Configuration")
    print("价格突破策略 - 参数配置")
    print("=" * 60)
    
    print("\nAvailable Parameter Options (可用参数选项):")
    
    options = get_param_options()
    descriptions = get_param_descriptions()
    
    for param, values in options.items():
        desc = descriptions[param]
        print(f"\n{param} ({desc['name_zh']}):")
        print(f"  - Values: {values}")
        if 'time_mapping' in desc:
            print("  - Time mapping:")
            for val in values:
                print(f"    {val}: {desc['time_mapping'][val]}")
    
    print(f"\nNote (注意事项):")
    print("  - No default parameters provided (不提供默认参数)")
    print("  - All parameters must be explicitly specified (所有参数必须显式指定)")
    print("  - Parameters must be from available options (参数必须来自可用选项)")
    
    print(f"\nParameter Validation Example (参数验证示例):")
    test_params = {'window_B': 1440, 'window_S': 60, 'crit': 1.0}
    is_valid, errors = validate_params(test_params)
    print(f"  Test params: {test_params}")
    print(f"  Valid: {is_valid}")
    if errors:
        print(f"  Errors: {errors}")
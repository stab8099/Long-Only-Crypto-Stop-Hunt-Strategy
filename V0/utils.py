#!/usr/bin/env python3
"""
Stop Hunt策略工具函数
包含参数解析、数据加载等功能
"""

import pandas as pd
import numpy as np
import os
from itertools import product
from typing import List, Dict, Tuple
from config import WINDOW_COMBINATIONS, FIXED_PARAMS, DYNAMIC_PARAMS, PARAM_DEPENDENCIES, SUPPORTED_CRYPTOS, DATA_FILE_SUFFIX

def parse_params_file(params_file: str) -> Dict[str, List]:
    """
    解析params.txt文件，提取参数范围
    
    Args:
        params_file: 参数文件路径
        
    Returns:
        参数字典，包含每个参数的可选值列表
    """
    params = {}
    
    with open(params_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line or ':' not in line:
                continue
            
            # 解析参数行
            param_name, param_values = line.split(':', 1)
            param_name = param_name.strip()
            param_values = param_values.strip()
            
            if param_name.startswith('#'):
                continue
            
            # 解析参数值
            if ',' in param_values:
                # 多个值用逗号分隔
                values = []
                for v in param_values.split(','):
                    v = v.strip()
                    # 处理特殊条件（如"720&能被window_B整除"）
                    if '&' in v:
                        v = v.split('&')[0].strip()
                    try:
                        values.append(float(v))
                    except ValueError:
                        continue
                if values:
                    params[param_name] = values
    
    # 处理特殊的参数约束和映射
    if 'volumeExit_multiplier' not in params and 'volume_multiplier' in params:
        params['volumeExit_multiplier'] = params['volume_multiplier']
    
    if 'exitRatio_threshold' not in params and 'taker_buy_ratio_threshold' in params:
        params['exitRatio_threshold'] = params['taker_buy_ratio_threshold']
    
    if 'taker_sell_ratio_threshold' not in params and 'taker_buy_ratio_threshold' in params:
        params['taker_sell_ratio_threshold'] = params['taker_buy_ratio_threshold']
    
    if 'cvd_smooth_window' not in params and 'volume_lookback_period' in params:
        params['cvd_smooth_window'] = params['volume_lookback_period']
    
    return params

def validate_param_combination(params: Dict) -> bool:
    """
    验证参数组合的有效性
    
    Args:
        params: 参数字典
        
    Returns:
        是否为有效的参数组合
    """
    try:
        # 约束1: window_B > window_S
        if params['window_B'] <= params['window_S']:
            return False
        
        # 约束2: 大周期窗口长度应被小周期窗口长度整除
        if params['window_B'] % params['window_S'] != 0:
            return False
        
        # 约束3: volume_lookback_period < window_S
        if params['volume_lookback_period'] >= params['window_S']:
            return False
        
        # 约束4: cvd_smooth_window < window_S
        if params['cvd_smooth_window'] >= params['window_S']:
            return False
        
        # 约束5: 所有必要参数都存在
        required_params = ['window_B', 'window_S', 'rebound_threshold', 'volume_multiplier', 
                          'taker_buy_ratio_threshold', 'exitRatio_threshold', 'volume_lookback_period',
                          'cvd_smooth_window', 'volumeExit_multiplier', 'taker_sell_ratio_threshold']
        
        for param in required_params:
            if param not in params:
                return False
        
        return True
        
    except KeyError as e:
        print(f"KeyError in validation: {e}")
        return False

def generate_param_combinations(param_ranges: Dict[str, List]) -> List[Dict]:
    """
    生成所有有效的参数组合（限制为组合A和B）
    
    Args:
        param_ranges: 参数范围字典
        
    Returns:
        有效参数组合列表
    """
    valid_combinations = []
    
    # 遍历预定义的窗口组合（A和B）
    for combo_name, window_config in WINDOW_COMBINATIONS.items():
        # 获取其他需要组合的参数（排除window_B和window_S）
        other_params = {k: v for k, v in param_ranges.items() 
                       if k not in ['window_B', 'window_S']}
        
        # 生成其他参数的所有组合
        if other_params:
            param_names = list(other_params.keys())
            param_values = list(other_params.values())
            all_combinations = list(product(*param_values))
            
            for combination in all_combinations:
                # 创建参数字典
                params = dict(zip(param_names, combination))
                
                # 添加固定的窗口参数
                params.update(window_config)
                
                # 添加固定参数
                params.update(FIXED_PARAMS)
                
                # 添加动态参数（根据组合类型）
                if combo_name in DYNAMIC_PARAMS:
                    params.update(DYNAMIC_PARAMS[combo_name])
                
                # 添加依赖参数
                for dependent_param, source_param in PARAM_DEPENDENCIES.items():
                    if source_param in params:
                        params[dependent_param] = params[source_param]
                
                # 验证参数组合的有效性
                if validate_param_combination(params):
                    params['combo_name'] = combo_name
                    valid_combinations.append(params)
    
    return valid_combinations

def load_data(window_S: int, window_B: int, data_dir: str, crypto: str = 'BTC') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    加载指定频率的数据
    
    Args:
        window_S: 小周期频率（分钟）
        window_B: 大周期频率（分钟）
        data_dir: 数据目录路径
        crypto: 加密货币代码 ('BTC', 'ETH', 'SOL')
        
    Returns:
        (df_1m, df_S, df_B) 三个DataFrame
    """
    # 构建文件前缀
    file_prefix = f"{crypto}{DATA_FILE_SUFFIX}"
    
    # 加载1分钟数据
    df_1m_path = os.path.join(data_dir, f'{file_prefix}_1m.h5')
    df_1m = pd.read_hdf(df_1m_path)
    
    # 加载小周期数据
    df_S_path = os.path.join(data_dir, f'{file_prefix}_{window_S}m.h5')
    df_S = pd.read_hdf(df_S_path)
    
    # 加载大周期数据
    df_B_path = os.path.join(data_dir, f'{file_prefix}_{window_B}m.h5')
    df_B = pd.read_hdf(df_B_path)
    
    return df_1m, df_S, df_B

def split_train_test_data(df: pd.DataFrame, test_start_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    分割训练集和测试集数据
    
    Args:
        df: 原始数据DataFrame
        test_start_date: 测试集开始日期 (格式: 'YYYY-MM-DD')
        
    Returns:
        (train_df, test_df) 训练集和测试集DataFrame
    """
    # 确保索引是datetime类型
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    # 分割数据
    train_df = df[df.index < test_start_date]
    test_df = df[df.index >= test_start_date]
    
    return train_df, test_df

def calculate_performance_metrics(returns: pd.Series) -> Dict:
    """
    计算策略性能指标
    
    Args:
        returns: 收益率序列
        
    Returns:
        性能指标字典
    """
    if len(returns) == 0 or returns.sum() == 0:
        return {
            'total_return': 0.0,
            'annual_return': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0,
            'num_trades': 0
        }
    
    # 计算累积收益
    cum_returns = (1 + returns).cumprod()
    total_return = cum_returns.iloc[-1] - 1
    
    # 计算年化收益率（假设252个交易日）
    days = len(returns) / (60 * 24 / returns.index.freq.delta.total_seconds() * 60) if hasattr(returns.index, 'freq') else len(returns)
    years = days / 365.25
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
    
    # 计算夏普比率
    if returns.std() > 0:
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252)
    else:
        sharpe_ratio = 0
    
    # 计算最大回撤
    rolling_max = cum_returns.expanding().max()
    drawdown = (cum_returns - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    # 计算交易次数（简化版本）
    non_zero_returns = returns[returns != 0]
    num_trades = len(non_zero_returns)
    
    return {
        'total_return': total_return,
        'annual_return': annual_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'num_trades': num_trades
    }

def print_param_summary(param_ranges: Dict[str, List]) -> None:
    """
    打印参数摘要信息
    
    Args:
        param_ranges: 参数范围字典
    """
    print("参数范围摘要:")
    print("=" * 50)
    
    for param_name, values in param_ranges.items():
        print(f"{param_name:25}: {values}")
    
    # 计算总的参数组合数
    total_combinations = 1
    for values in param_ranges.values():
        total_combinations *= len(values)
    
    print(f"\n理论总组合数: {total_combinations:,}")
    
    # 生成有效组合并计算实际数量
    valid_combinations = generate_param_combinations(param_ranges)
    print(f"有效组合数: {len(valid_combinations):,}")
    print(f"有效率: {len(valid_combinations)/total_combinations*100:.1f}%")

def format_param_string(params: Dict) -> str:
    """
    格式化参数字典为字符串，用于图例显示
    
    Args:
        params: 参数字典
        
    Returns:
        格式化的参数字符串
    """
    # 选择关键参数用于显示
    key_params = ['combo_name', 'rebound_threshold', 'volume_multiplier', 'taker_buy_ratio_threshold', 'exitRatio_threshold']
    
    param_parts = []
    for key in key_params:
        if key in params:
            if key == 'combo_name':
                param_parts.append(f"组合{params[key]}")
            elif isinstance(params[key], float):
                param_parts.append(f"{key.split('_')[0]}={params[key]:.3f}")
            else:
                param_parts.append(f"{key.split('_')[0]}={params[key]}")
    
    return ", ".join(param_parts)

if __name__ == "__main__":
    # 测试参数解析
    params_file = "params.txt"
    
    if os.path.exists(params_file):
        print("测试参数解析...")
        param_ranges = parse_params_file(params_file)
        print_param_summary(param_ranges)
        
        print("\n前5个有效参数组合:")
        valid_combinations = generate_param_combinations(param_ranges)
        for i, params in enumerate(valid_combinations[:5]):
            print(f"{i+1}: {format_param_string(params)}")
    else:
        print(f"参数文件 {params_file} 不存在")
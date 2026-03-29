#!/usr/bin/env python3
"""
Stop Hunt策略配置文件
定义全局配置参数
"""

from datetime import datetime

# 测试集分割日期
TEST_SET_START_DATE = '2025-04-01'

# 支持的加密货币列表
SUPPORTED_CRYPTOS = ['BTC', 'ETH', 'SOL']

# 数据文件后缀
DATA_FILE_SUFFIX = 'USDT_SPOT'

# 固定参数（根据params.txt的约束）
# 注意：volume_lookback_period 需要根据不同的window_S动态调整
FIXED_PARAMS = {
    'cvd_smooth_window': 3
}

# 针对不同组合的动态参数
DYNAMIC_PARAMS = {
    'A': {'volume_lookback_period': 4},  # window_S=5, 所以volume_lookback_period < 5
    'B': {'volume_lookback_period': 12}  # window_S=15, 所以volume_lookback_period < 15
}

# 窗口组合定义
WINDOW_COMBINATIONS = {
    'A': {'window_B': 60, 'window_S': 5, 'description': '日内交易'},
    'B': {'window_B': 240, 'window_S': 15, 'description': '波段交易'}
}

# 参数依赖关系（根据params.txt的注释）
PARAM_DEPENDENCIES = {
    'volumeExit_multiplier': 'volume_multiplier',  # volumeExit_multiplier = volume_multiplier
    'taker_sell_ratio_threshold': 'taker_buy_ratio_threshold'  # taker_sell_ratio_threshold = taker_buy_ratio_threshold
}

# 图表配置
CHART_CONFIG = {
    'figsize': (15, 10),
    'colors': 'tab20',
    'train_test_split_color': 'red',
    'train_test_split_linestyle': '--',
    'train_test_split_alpha': 0.8,
    'train_test_split_linewidth': 2,
    'grid_alpha': 0.3,
    'legend_fontsize': 9,
    'title_fontsize': 16,
    'label_fontsize': 12
}

# 文件路径配置
BASE_DIR = "/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V0"
DATA_DIR = f"{BASE_DIR}/dataset"
RESULTS_DIR = f"{BASE_DIR}/results"
PARAMS_FILE = f"{BASE_DIR}/params.txt"

# 中文字体配置
FONT_CONFIG = {
    'font.sans-serif': ['SimHei', 'Arial Unicode MS', 'DejaVu Sans'],
    'axes.unicode_minus': False
}

# 性能指标配置
PERFORMANCE_METRICS = [
    'total_return',
    'annual_return', 
    'sharpe_ratio',
    'max_drawdown',
    'num_trades'
]

# 日志配置
LOG_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(levelname)s - %(message)s',
    'datefmt': '%Y-%m-%d %H:%M:%S'
}
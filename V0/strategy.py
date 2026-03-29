#!/usr/bin/env python3
"""
Stop Hunt策略 - 完整实现
基于核心代码记录1.txt的更新版本

策略核心变更:
1. 数据频率为4小时
2. 策略每4小时执行一次检查
3. 小周期使用最近5天数据，大周期使用5-65天历史数据
4. 做多条件2: 当前价格 >= 0.8 * low_S + 0.2 * low_B
5. 做空条件2: 当前价格 <= 1.2 * high_B - 0.2 * high_S
6. 交易量比较: 最新3个4小时周期 vs 第4-6个4小时周期
7. CVD平滑窗口: 12小时 (3个4小时周期)
8. Taker比例阈值: 多单0.53, 空单0.47

重要说明:
- 所有输入数据(df)都是4小时频率
- df参数包含完整的历史数据，函数内部会根据需要切片
- 小周期窗口: 最近5天 (30个4小时周期)
- 大周期窗口: 5-65天 (第30-390个4小时周期)
"""

import pandas as pd

def check_long_entry_conditions(df: pd.DataFrame, params: dict) -> bool:
    """
    检查多单入场条件 - 使用4小时频率数据
    
    Args:
        df: 4小时频率的完整历史数据
        params: 策略参数
        
    Returns:
        是否满足多单入场条件
    """
    try:
        # 确保有足够的数据
        small_period_days = 5  # 最近5天的小周期数据
        big_period_start = 5   # 大周期从第5天开始
        big_period_end = 65    # 大周期到第65天结束
        
        # 计算需要的数据长度 (每天6个4小时周期)
        small_bars_needed = small_period_days * 6
        big_bars_needed = big_period_end * 6
        
        if len(df) < big_bars_needed:
            return False
        
        # Condition 1: 小周期价格的最低点（最近5D）低于大周期价格的最低点（5D-65D）
        recent_S = df.iloc[-small_bars_needed:]  # 最近5天的小周期数据
        historical_B = df.iloc[-(big_period_end*6):-(big_period_start*6)]  # 5D-65D的大周期数据
        
        low_S = recent_S['low'].min()
        low_B = historical_B['low'].min()
        condition1 = low_S < low_B
        
        # Condition 2: 小周期收盘价格跟小周期的最低点相比出现一定幅度的反转
        # 新公式: 最新价格 >= 0.8 * low_S + 0.2 * low_B
        current_price = df['close'].iloc[-1]
        threshold_price = 0.8 * low_S + 0.2 * low_B
        condition2 = current_price >= threshold_price
        
        # Condition 3: 交易量剧增
        # 用最新的3个4小时的交易量之和与最新的第4-6个4小时的交易量之和比较
        if len(df) < 6:
            return False
            
        recent_volume_sum = df['volume'].iloc[-3:].sum()  # 最新3个周期
        prev_volume_sum = df['volume'].iloc[-6:-3].sum()  # 第4-6个周期
        volume_multiplier = params.get('volume_multiplier', 1.5)
        condition3 = recent_volume_sum > prev_volume_sum * volume_multiplier
        
        # Condition 4: 小周期内的Taker Buy在小周期的交易量中占比较高
        if len(df) < 6:
            return False

        current_volume = df['volume'].iloc[-3:].sum()
        taker_buy_volume = df['taker_buy_volume'].iloc[-3:].sum()
        taker_buy_ratio_threshold = params.get('taker_buy_ratio_threshold', 0.53)
        condition4 = (taker_buy_volume / current_volume) >= taker_buy_ratio_threshold if current_volume > 0 else False
        
        # Condition 5: 相较于大周期，小周期的价格创了新低，但CVD并没有创出新低
        # CVD平滑窗口改为12小时 (3个4小时周期)
        cvd_smooth_window = params.get('cvd_smooth_window', 3)  # 12h = 3 * 4h
        
        # 找到大周期最低点所在的时间
        low_B_idx = historical_B['low'].idxmin()
        
        # 找到小周期最低点所在的时间
        low_S_idx = recent_S['low'].idxmin()
        
        # 使用4小时数据计算CVD
        try:
            # 大周期低点时的CVD (取前3个4小时周期的平均)
            low_B_pos = df.index.get_loc(low_B_idx)
            if low_B_pos >= cvd_smooth_window:
                cvd_window_B = df['cvd'].iloc[low_B_pos - cvd_smooth_window + 1 : low_B_pos + 1]
                avg_cvd_at_low_B = cvd_window_B.mean()
            else:
                return False
                
            # 小周期低点时的CVD (取前3个4小时周期的平均)
            low_S_pos = df.index.get_loc(low_S_idx)
            if low_S_pos >= cvd_smooth_window:
                cvd_window_S = df['cvd'].iloc[low_S_pos - cvd_smooth_window + 1 : low_S_pos + 1]
                avg_cvd_at_low_S = cvd_window_S.mean()
            else:
                return False
                
        except (KeyError, IndexError):
            return False
        
        condition5 = avg_cvd_at_low_S > avg_cvd_at_low_B
        
        return condition1 and condition2 and condition3 and condition4 and condition5
        
    except Exception:
        return False

def check_short_entry_conditions(df: pd.DataFrame, params: dict) -> bool:
    """
    检查空单入场条件 - 使用4小时频率数据
    
    Args:
        df: 4小时频率的完整历史数据
        params: 策略参数
        
    Returns:
        是否满足空单入场条件
    """
    try:
        # 确保有足够的数据
        small_period_days = 5  # 最近5天的小周期数据
        big_period_end = 65    # 大周期到第65天结束
        
        # 计算需要的数据长度 (每天6个4小时周期)
        small_bars_needed = small_period_days * 6
        big_bars_needed = big_period_end * 6
        
        if len(df) < big_bars_needed:
            return False
        
        # Condition 1: 小周期价格的最高点（最近5D）高于大周期价格的最高点（5D-65D）
        recent_S = df.iloc[-small_bars_needed:]  # 最近5天的小周期数据
        historical_B = df.iloc[-big_bars_needed:-small_bars_needed]  # 5D-65D的大周期数据
        
        high_S = recent_S['high'].max()
        high_B = historical_B['high'].max()
        condition_1 = high_S > high_B
        
        # Condition 2: 小周期收盘价格跟小周期的最高点相比出现一定幅度的反转
        # 新公式: 最新价格 <= 1.2 * high_B - 0.2 * high_S
        current_price = df['close'].iloc[-1]
        threshold_price = 1.2 * high_B - 0.2 * high_S
        condition_2 = current_price <= threshold_price
        
        # Condition 3: 交易量剧增
        # 用最新的3个4小时的交易量之和与最新的第4-6个4小时的交易量之和比较
        if len(df) < 6:
            return False
            
        recent_volume_sum = df['volume'].iloc[-3:].sum()  # 最新3个周期
        prev_volume_sum = df['volume'].iloc[-6:-3].sum()  # 第4-6个周期
        volume_multiplier = params.get('volume_multiplier', 1.5)
        condition_3 = recent_volume_sum > prev_volume_sum * volume_multiplier
        
        # Condition 4: 小周期内的Taker Sell在小周期的交易量中占比较高
        if len(df) < 6:
            return False

        current_volume = df['volume'].iloc[-3:].sum()
        taker_sell_volume = df['taker_buy_volume'].iloc[-3:].sum()
        # 空单使用taker_sell_ratio = 1 - taker_buy_ratio = 1 - 0.53 = 0.47
        taker_sell_ratio_threshold = params.get('taker_sell_ratio_threshold', 0.47)
        condition_4 = (taker_sell_volume / current_volume) >= taker_sell_ratio_threshold if current_volume > 0 else False
        
        # Condition 5: 相较于大周期，小周期的价格创了新高，但CVD并没有创出新高
        # CVD平滑窗口改为12小时 (3个4小时周期)
        cvd_smooth_window = params.get('cvd_smooth_window', 3)  # 12h = 3 * 4h
        
        # 找到大周期最高点所在的时间
        high_B_idx = historical_B['high'].idxmax()
        
        # 找到小周期最高点所在的时间
        high_S_idx = recent_S['high'].idxmax()
        
        # 使用4小时数据计算CVD
        try:
            # 大周期高点时的CVD (取前3个4小时周期的平均)
            high_B_pos = df.index.get_loc(high_B_idx)
            if high_B_pos >= cvd_smooth_window:
                cvd_window_B = df['cvd'].iloc[high_B_pos - cvd_smooth_window + 1 : high_B_pos + 1]
                avg_cvd_at_high_B = cvd_window_B.mean()
            else:
                return False
                
            # 小周期高点时的CVD (取前3个4小时周期的平均)
            high_S_pos = df.index.get_loc(high_S_idx)
            if high_S_pos >= cvd_smooth_window:
                cvd_window_S = df['cvd'].iloc[high_S_pos - cvd_smooth_window + 1 : high_S_pos + 1]
                avg_cvd_at_high_S = cvd_window_S.mean()
            else:
                return False
                
        except (KeyError, IndexError):
            return False
        
        condition_5 = avg_cvd_at_high_S < avg_cvd_at_high_B
        
        return condition_1 and condition_2 and condition_3 and condition_4 and condition_5
        
    except Exception:
        return False

def check_exit_conditions(df: pd.DataFrame, position_info: dict, params: dict) -> bool:
    """
    检查出场条件（动量触发式出场_B）
    注意：出场条件保持不变，但适配4小时周期
    
    出场逻辑：止盈条件 OR 止损条件
    - 止盈条件：成交量高潮
    - 止损条件：价格跌破/突破止损位
    
    Args:
        df: 4小时频率数据
        position_info: 持仓信息 {'side': 'long'/'short', 'entry_price': float, 'entry_low/high': float}
        params: 策略参数
        
    Returns:
        是否满足出场条件
    """
    try:
        # 确保有足够的数据来计算成交量条件
        if len(df) < 6:  # 至少需要6个4小时的数据
            return False
        
        # 成交量条件（止盈条件）- 使用与入场相同的逻辑
        recent_volume_sum = df['volume'].iloc[-3:].sum()  # 最新3个周期
        prev_volume_sum = df['volume'].iloc[-6:-3].sum()  # 第4-6个周期
        volume_exit_multiplier = params.get('volumeExit_multiplier', 1.5)  # 出场的倍数可以更高
        
        volume_condition = recent_volume_sum > prev_volume_sum * volume_exit_multiplier
        
        if position_info['side'] == 'long':
            # 多单出场
            # 止盈条件：成交量高潮
            profit_condition = volume_condition
            
            # 止损条件：跌破入场时的最低价
            stop_loss_condition = df['low'].iloc[-1] < position_info['entry_low']
            
            # 出场条件：止盈 OR 止损
            return profit_condition or stop_loss_condition
            
        elif position_info['side'] == 'short':
            # 空单出场
            # 止盈条件：成交量高潮
            profit_condition = volume_condition
            
            # 止损条件：突破入场时的最高价
            stop_loss_condition = df['high'].iloc[-1] > position_info['entry_high']
            
            # 出场条件：止盈 OR 止损
            return profit_condition or stop_loss_condition
        
        return False
        
    except Exception:
        return False

def run_strategy(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    运行Stop Hunt策略 - 使用4小时频率数据
    
    Args:
        df: 4小时频率的完整历史数据
        params: 策略参数，包含:
            - enable_exit_signals (bool, 可选): 是否启用出场信号，默认True
            - 其他策略参数...
        
    Returns:
        包含交易信号的DataFrame
        signal列: 1=开多, -1=开空, 2=平多, -2=平空, 0=无信号
    """
    
    # 初始化结果DataFrame
    signals = pd.DataFrame(index=df.index)
    signals['signal'] = 0  # 0: 无信号, 1: 开多, -1: 开空, 2: 平多, -2: 平空
    signals['position'] = 0  # 当前持仓状态
    signals['price'] = df['close']
    
    position_info = None
    current_position = 0
    
    # 遍历每个时间点 - 适配4小时策略执行
    # 需要足够的数据来计算所有条件
    min_bars_needed = 65 * 6  # 65天*6个4小时周期 = 390个周期
    for i in range(min_bars_needed, len(df)):
        
        # 获取当前数据切片
        df_current = df.iloc[:i+1]
        
        # 检查是否有足够的数据
        if len(df_current) < 390:  # 至少需要65天的数据
            continue
        
        # 如果没有持仓，检查入场条件
        if current_position == 0:
            
            # 检查多单入场
            if check_long_entry_conditions(df_current, params):
                signals.iloc[i, signals.columns.get_loc('signal')] = 1
                current_position = 1
                position_info = {
                    'side': 'long',
                    'entry_price': df_current['close'].iloc[-1],
                    'entry_low': df_current['low'].iloc[-1],
                    'entry_time': df_current.index[-1]
                }
            
            # 检查空单入场
            elif check_short_entry_conditions(df_current, params):
                signals.iloc[i, signals.columns.get_loc('signal')] = -1
                current_position = -1
                position_info = {
                    'side': 'short',
                    'entry_price': df_current['close'].iloc[-1],
                    'entry_high': df_current['high'].iloc[-1],
                    'entry_time': df_current.index[-1]
                }
        
        # 如果有持仓，检查出场条件（可通过参数控制是否启用）
        elif current_position != 0 and position_info is not None:
            
            # 检查是否启用出场信号，默认启用以保持向后兼容
            enable_exit_signals = params.get('enable_exit_signals', True)
            
            if enable_exit_signals and check_exit_conditions(df_current, position_info, params):
                if current_position == 1:
                    signals.iloc[i, signals.columns.get_loc('signal')] = 2  # 平多
                elif current_position == -1:
                    signals.iloc[i, signals.columns.get_loc('signal')] = -2  # 平空
                
                current_position = 0
                position_info = None
        
        # 更新持仓状态
        signals.iloc[i, signals.columns.get_loc('position')] = current_position
    
    return signals

def calculate_returns(signals: pd.DataFrame) -> pd.Series:
    """
    根据交易信号计算收益率
    
    Args:
        signals: 包含交易信号的DataFrame
        
    Returns:
        收益率序列
    """
    returns = pd.Series(0.0, index=signals.index)
    
    # 找到所有的开仓和平仓信号
    entry_signals = signals[signals['signal'].isin([1, -1])]
    exit_signals = signals[signals['signal'].isin([2, -2])]
    
    # 配对开仓和平仓信号
    for entry_idx, entry_row in entry_signals.iterrows():
        # 找到对应的平仓信号
        if entry_row['signal'] == 1:  # 开多
            exit_signal = exit_signals[(exit_signals.index > entry_idx) & (exit_signals['signal'] == 2)]
        elif entry_row['signal'] == -1:  # 开空
            exit_signal = exit_signals[(exit_signals.index > entry_idx) & (exit_signals['signal'] == -2)]
        else:
            continue
        
        if len(exit_signal) > 0:
            exit_idx = exit_signal.index[0]
            entry_price = entry_row['price']
            exit_price = signals.loc[exit_idx, 'price']
            
            # 计算收益率
            if entry_row['signal'] == 1:  # 多单
                trade_return = (exit_price - entry_price) / entry_price
            else:  # 空单
                trade_return = (entry_price - exit_price) / entry_price
            
            # 将收益分配到持仓期间
            position_period = signals[(signals.index >= entry_idx) & (signals.index <= exit_idx)]
            if len(position_period) > 1:
                daily_return = trade_return / len(position_period)
                for idx in position_period.index:
                    returns.loc[idx] = daily_return
    
    return returns

if __name__ == "__main__":
    print("Stop Hunt Strategy - 策略函数已准备就绪")
    print("更新内容:")
    print("✓ 数据频率从1分钟改为4小时")
    print("✓ 策略每4小时执行一次")
    print("✓ 小周期使用最近5天数据，大周期使用5-65天历史数据")
    print("✓ 新的价格反转条件公式")
    print("✓ 交易量比较逻辑更新为周期求和比较")
    print("✓ CVD平滑窗口调整为12小时 (3个4小时周期)")
    print("✓ Taker比例阈值: 做多0.53, 做空0.47")
    print("\n使用方法:")
    print("1. 加载数据: df (4小时频率数据，需包含 OHLCV、taker_buy/sell_volume、cvd 等字段)")
    print("2. 设置参数: params = {")
    print("   'volume_multiplier': 1.3,")
    print("   'taker_buy_ratio_threshold': 0.53,")
    print("   'taker_sell_ratio_threshold': 0.47,")
    print("   'cvd_smooth_window': 3,  # 3个4小时周期 = 12小时")
    print("   'volumeExit_multiplier': 1.5,")
    print("   'enable_exit_signals': True  # False=只生成入场信号, True=生成入场+出场信号")
    print("}")
    print("3. 运行策略: signals = run_strategy(df, params)")
    print("4. 计算收益: returns = calculate_returns(signals)")
    print("\n注意: 设置 'enable_exit_signals': False 可以只触发入场信号，保留出场逻辑代码用于后续修改")
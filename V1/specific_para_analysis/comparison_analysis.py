import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import numpy as np
from scipy.stats import pearsonr

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']  # 用于正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用于正常显示负号

# 读取交易数据
csv_path = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/strategy_price_15m/20180_1440_1.0_15m_backtest/backtest_1m/BTCUSDT_price_1m_v7.csv'
df = pd.read_csv(csv_path)

# 读取BTC价格数据
btc_price_path = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V0/dataset/BTCUSDT_SPOT.h5'
btc_df = pd.read_hdf(btc_price_path)
btc_df.index = pd.to_datetime(btc_df.index)

# 转换时间列为datetime格式
df['entry_time'] = pd.to_datetime(df['entry_time'])
df['exit_time'] = pd.to_datetime(df['exit_time'])  # 使用正确的列名
df['leave_time'] = df['exit_time']  # 保持兼容性

# 初始资金和每次投入金额
initial_capital = 10.0  # 初始资金10元
investment_per_trade = 1.0  # 每次固定投入1元

# 计算每笔交易的收益率
def calculate_return(row):
    """计算每笔交易的收益率"""
    if row['position_type'] == 'long':
        # 做多：(出场价 - 入场价) / 入场价
        return (row['exit_price'] - row['entry_price']) / row['entry_price']
    else:  # short
        # 做空：(入场价 - 出场价) / 入场价
        return (row['entry_price'] - row['exit_price']) / row['entry_price']

# 计算每笔交易的收益率
df['return_rate'] = df.apply(calculate_return, axis=1)

# 计算每笔交易的实际收益（基于1元投入）
df['trade_profit'] = df['return_rate'] * investment_per_trade

# ===== 分离做多和做空数据 =====
# 分离做多和做空的交易数据
long_df = df[df['position_type'] == 'long'].copy()
short_df = df[df['position_type'] == 'short'].copy()

print(f"\n=== 数据分离统计 ===")
print(f"总交易数: {len(df)}")
print(f"做多交易数: {len(long_df)}")
print(f"做空交易数: {len(short_df)}")

# ===== 分别计算累积资金 =====
def calculate_cumulative_capital(trade_df, start_capital):
    """计算累积资金曲线"""
    if len(trade_df) == 0:
        return pd.DataFrame({'time': [], 'capital': [], 'cumulative_return': []})
    
    cumulative_capital = [start_capital]
    current_capital = start_capital
    
    for profit in trade_df['trade_profit']:
        current_capital += profit
        cumulative_capital.append(current_capital)
    
    cumulative_df = pd.DataFrame({
        'time': [trade_df['entry_time'].iloc[0]] + trade_df['leave_time'].tolist(),
        'capital': cumulative_capital
    })
    cumulative_df['cumulative_return'] = cumulative_df['capital'] - start_capital
    return cumulative_df

# 计算总体累积资金
cumulative_capital = [initial_capital]
current_capital = initial_capital

for profit in df['trade_profit']:
    current_capital += profit
    cumulative_capital.append(current_capital)

# 创建总体累积资金DataFrame
cumulative_df = pd.DataFrame({
    'time': [df['entry_time'].iloc[0]] + df['leave_time'].tolist(),
    'capital': cumulative_capital
})
cumulative_df['cumulative_return'] = cumulative_df['capital'] - initial_capital

# 分别计算做多和做空的累积资金
long_cumulative_df = calculate_cumulative_capital(long_df, initial_capital / 2)  # 假设各分配一半资金
short_cumulative_df = calculate_cumulative_capital(short_df, initial_capital / 2)

# 按月分组计算月度收益
df['month'] = df['leave_time'].dt.to_period('M')
monthly_returns = df.groupby('month')['trade_profit'].sum()

# 分别计算做多和做空的月度收益
if len(long_df) > 0:
    long_df['month'] = long_df['leave_time'].dt.to_period('M')
    long_monthly_returns = long_df.groupby('month')['trade_profit'].sum()
else:
    long_monthly_returns = pd.Series(dtype=float)

if len(short_df) > 0:
    short_df['month'] = short_df['leave_time'].dt.to_period('M')
    short_monthly_returns = short_df.groupby('month')['trade_profit'].sum()
else:
    short_monthly_returns = pd.Series(dtype=float)

# 计算BTC月度价格涨幅
btc_df['month'] = btc_df.index.to_period('M')
btc_monthly = btc_df.groupby('month')['close'].agg(['first', 'last'])
btc_monthly['return_rate'] = (btc_monthly['last'] - btc_monthly['first']) / btc_monthly['first'] * 100

# 确保月度数据对齐
common_months = monthly_returns.index.intersection(btc_monthly.index)
monthly_returns = monthly_returns[common_months]
btc_monthly_returns = btc_monthly.loc[common_months, 'return_rate']

# 创建图形 - 修改为2x2布局用于对比分析
fig = plt.figure(figsize=(20, 12))

# 创建子图布局
gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1], hspace=0.3, wspace=0.2)

# 主图：总体累积收益曲线
ax_main = fig.add_subplot(gs[0, :])

# 左侧：做多分析
ax_long_monthly = fig.add_subplot(gs[1, 0])
ax_long_stats = fig.add_subplot(gs[2, 0])

# 右侧：做空分析
ax_short_monthly = fig.add_subplot(gs[1, 1])
ax_short_stats = fig.add_subplot(gs[2, 1])

# 主图：总体累积收益曲线及做多做空对比
ax_main.plot(cumulative_df['time'], cumulative_df['cumulative_return'], 
            color='purple', linewidth=3, label='总体累积收益', alpha=0.8)

# 绘制做多和做空的分别累积收益曲线
if len(long_cumulative_df) > 0:
    ax_main.plot(long_cumulative_df['time'], long_cumulative_df['cumulative_return'], 
                color='green', linewidth=2, label='做多累积收益', alpha=0.7)

if len(short_cumulative_df) > 0:
    ax_main.plot(short_cumulative_df['time'], short_cumulative_df['cumulative_return'], 
                color='red', linewidth=2, label='做空累积收益', alpha=0.7)

ax_main.fill_between(cumulative_df['time'], 0, cumulative_df['cumulative_return'].values, 
                    alpha=0.2, color='purple')
ax_main.set_ylabel('累积收益（元）', fontsize=12)
ax_main.set_title('BTCUSDT交易策略收益对比分析\n初始资金: 10元, 每次投入: 1元', fontsize=16, fontweight='bold')
ax_main.grid(True, alpha=0.3)
ax_main.legend(loc='upper right')
ax_main.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=0.5)

# ===== 计算分别统计信息 =====
def calculate_stats(trade_df, position_type):
    """计算交易统计信息"""
    if len(trade_df) == 0:
        return {
            'total_trades': 0, 'winning_trades': 0, 'win_rate': 0,
            'total_profit': 0, 'avg_profit': 0, 'max_profit': 0, 'min_profit': 0
        }
    
    total_trades = len(trade_df)
    winning_trades = len(trade_df[trade_df['return_rate'] > 0])
    win_rate = winning_trades / total_trades * 100 if total_trades > 0 else 0
    total_profit = trade_df['trade_profit'].sum()
    avg_profit = trade_df['trade_profit'].mean()
    max_profit = trade_df['trade_profit'].max()
    min_profit = trade_df['trade_profit'].min()
    
    return {
        'total_trades': total_trades,
        'winning_trades': winning_trades,
        'win_rate': win_rate,
        'total_profit': total_profit,
        'avg_profit': avg_profit,
        'max_profit': max_profit,
        'min_profit': min_profit
    }

# 计算总体统计
final_capital = cumulative_df['capital'].iloc[-1]
total_return = final_capital - initial_capital
total_return_rate = (final_capital - initial_capital) / initial_capital * 100
total_trades = len(df)
winning_trades = len(df[df['return_rate'] > 0])
win_rate = winning_trades / total_trades * 100

# 计算做多和做空的分别统计
long_stats = calculate_stats(long_df, 'long')
short_stats = calculate_stats(short_df, 'short')

# 在主图上添加总体统计信息
info_text = f'总体统计:\n最终资金: {final_capital:.2f}元\n' \
            f'总收益: {total_return:.2f}元 ({total_return_rate:.1f}%)\n' \
            f'总交易: {total_trades} | 胜率: {win_rate:.1f}%\n' \
            f'做多: {long_stats["total_trades"]} | 做空: {short_stats["total_trades"]}'
ax_main.text(0.02, 0.98, info_text, transform=ax_main.transAxes, 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
            verticalalignment='top', fontsize=11)

# ===== 绘制做多月度收益分析 =====
if len(long_monthly_returns) > 0:
    long_months = long_monthly_returns.index.to_timestamp()
    long_colors = ['darkgreen' if x > 0 else 'lightcoral' for x in long_monthly_returns.values]
    long_bars = ax_long_monthly.bar(long_months, long_monthly_returns.values, 
                                   width=20, color=long_colors, alpha=0.8, label='做多月度收益')
    
    # 添加数值标签
    for bar, value in zip(long_bars, long_monthly_returns.values):
        if abs(value) > 0.01:  # 只显示较大的数值
            ax_long_monthly.text(bar.get_x() + bar.get_width()/2, value, 
                               f'{value:.2f}', ha='center', va='bottom' if value > 0 else 'top',
                               fontsize=8, fontweight='bold')

ax_long_monthly.set_title('做多策略月度收益', fontsize=14, fontweight='bold', color='green')
ax_long_monthly.set_ylabel('收益（元）', fontsize=10)
ax_long_monthly.grid(True, alpha=0.3)
ax_long_monthly.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=0.5)

# ===== 绘制做空月度收益分析 =====
if len(short_monthly_returns) > 0:
    short_months = short_monthly_returns.index.to_timestamp()
    short_colors = ['darkgreen' if x > 0 else 'lightcoral' for x in short_monthly_returns.values]
    short_bars = ax_short_monthly.bar(short_months, short_monthly_returns.values, 
                                     width=20, color=short_colors, alpha=0.8, label='做空月度收益')
    
    # 添加数值标签
    for bar, value in zip(short_bars, short_monthly_returns.values):
        if abs(value) > 0.01:  # 只显示较大的数值
            ax_short_monthly.text(bar.get_x() + bar.get_width()/2, value, 
                                f'{value:.2f}', ha='center', va='bottom' if value > 0 else 'top',
                                fontsize=8, fontweight='bold')

ax_short_monthly.set_title('做空策略月度收益', fontsize=14, fontweight='bold', color='red')
ax_short_monthly.set_ylabel('收益（元）', fontsize=10)
ax_short_monthly.grid(True, alpha=0.3)
ax_short_monthly.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=0.5)

# ===== 绘制做多统计信息 =====
long_info = f'做多统计:\n' \
           f'交易次数: {long_stats["total_trades"]}\n' \
           f'胜率: {long_stats["win_rate"]:.1f}%\n' \
           f'总收益: {long_stats["total_profit"]:.2f}元\n' \
           f'平均收益: {long_stats["avg_profit"]:.4f}元\n' \
           f'最大盈利: {long_stats["max_profit"]:.4f}元\n' \
           f'最大亏损: {long_stats["min_profit"]:.4f}元'

ax_long_stats.text(0.05, 0.95, long_info, transform=ax_long_stats.transAxes,
                  bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
                  verticalalignment='top', fontsize=10)
ax_long_stats.set_xlim(0, 1)
ax_long_stats.set_ylim(0, 1)
ax_long_stats.axis('off')

# ===== 绘制做空统计信息 =====
short_info = f'做空统计:\n' \
            f'交易次数: {short_stats["total_trades"]}\n' \
            f'胜率: {short_stats["win_rate"]:.1f}%\n' \
            f'总收益: {short_stats["total_profit"]:.2f}元\n' \
            f'平均收益: {short_stats["avg_profit"]:.4f}元\n' \
            f'最大盈利: {short_stats["max_profit"]:.4f}元\n' \
            f'最大亏损: {short_stats["min_profit"]:.4f}元'

ax_short_stats.text(0.05, 0.95, short_info, transform=ax_short_stats.transAxes,
                   bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8),
                   verticalalignment='top', fontsize=10)
ax_short_stats.set_xlim(0, 1)
ax_short_stats.set_ylim(0, 1)
ax_short_stats.axis('off')

# 设置x轴日期格式
for ax in [ax_long_monthly, ax_short_monthly]:
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.tick_params(axis='x', rotation=45)

# 调整布局
plt.tight_layout()

# 保存图形
plt.savefig('/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/strategy_price_15m/20180_1440_1.0_15m_backtest/backtest_1m/trading_returns_comparison_analysis.png', dpi=300, bbox_inches='tight')
print("\n对比分析图形已保存至: /Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/strategy_price_15m/20180_1440_1.0_15m_backtest/backtest_1m/trading_returns_comparison_analysis.png")

# 关闭图形以避免显示
plt.close()

# ===== 打印详细对比统计信息 =====
print("\n" + "="*60)
print("                    交易策略对比分析报告")
print("="*60)

print(f"\n=== 总体统计信息 ===")
print(f"初始资金: {initial_capital}元")
print(f"每次投入: {investment_per_trade}元")
print(f"最终资金: {final_capital:.2f}元")
print(f"总收益: {total_return:.2f}元 ({total_return_rate:.1f}%)")
print(f"总交易次数: {total_trades}")
print(f"盈利交易: {winning_trades}")
print(f"亏损交易: {total_trades - winning_trades}")
print(f"胜率: {win_rate:.1f}%")
print(f"平均每笔收益: {df['trade_profit'].mean():.4f}元")
print(f"最大单笔盈利: {df['trade_profit'].max():.4f}元")
print(f"最大单笔亏损: {df['trade_profit'].min():.4f}元")

print(f"\n=== 做多策略统计 ===")
print(f"交易次数: {long_stats['total_trades']}")
print(f"盈利交易: {long_stats['winning_trades']}")
print(f"亏损交易: {long_stats['total_trades'] - long_stats['winning_trades']}")
print(f"胜率: {long_stats['win_rate']:.1f}%")
print(f"总收益: {long_stats['total_profit']:.2f}元")
print(f"平均每笔收益: {long_stats['avg_profit']:.4f}元")
print(f"最大单笔盈利: {long_stats['max_profit']:.4f}元")
print(f"最大单笔亏损: {long_stats['min_profit']:.4f}元")

print(f"\n=== 做空策略统计 ===")
print(f"交易次数: {short_stats['total_trades']}")
print(f"盈利交易: {short_stats['winning_trades']}")
print(f"亏损交易: {short_stats['total_trades'] - short_stats['winning_trades']}")
print(f"胜率: {short_stats['win_rate']:.1f}%")
print(f"总收益: {short_stats['total_profit']:.2f}元")
print(f"平均每笔收益: {short_stats['avg_profit']:.4f}元")
print(f"最大单笔盈利: {short_stats['max_profit']:.4f}元")
print(f"最大单笔亏损: {short_stats['min_profit']:.4f}元")

# 添加对比分析
print(f"\n=== 策略对比分析 ===")
if long_stats['total_trades'] > 0 and short_stats['total_trades'] > 0:
    print(f"做多 vs 做空收益对比: {long_stats['total_profit']:.2f} vs {short_stats['total_profit']:.2f}")
    print(f"做多 vs 做空胜率对比: {long_stats['win_rate']:.1f}% vs {short_stats['win_rate']:.1f}%")
    print(f"做多 vs 做空平均收益: {long_stats['avg_profit']:.4f} vs {short_stats['avg_profit']:.4f}")
    
    better_strategy = '做多' if long_stats['total_profit'] > short_stats['total_profit'] else '做空'
    profit_diff = abs(long_stats['total_profit'] - short_stats['total_profit'])
    print(f"\n表现更好的策略: {better_strategy} (超出{profit_diff:.2f}元)")
elif long_stats['total_trades'] > 0:
    print("仅有做多交易数据")
elif short_stats['total_trades'] > 0:
    print("仅有做空交易数据")
else:
    print("无交易数据")

# 计算策略与BTC的相关性
if len(monthly_returns) > 1 and len(btc_monthly_returns) > 1:
    correlation, p_value = pearsonr(monthly_returns.values, btc_monthly_returns.values)
    print(f"\n=== 策略与BTC相关性分析 ===")
    print(f"相关系数: {correlation:.3f}")
    print(f"P值: {p_value:.4f}")
    
    # 计算BTC总涨幅
    btc_start_price = btc_df[btc_df.index >= df['entry_time'].min()]['close'].iloc[0]
    btc_end_price = btc_df[btc_df.index <= df['leave_time'].max()]['close'].iloc[-1]
    btc_total_return = (btc_end_price - btc_start_price) / btc_start_price * 100
    print(f"\n同期BTC涨幅: {btc_total_return:.1f}%")
    print(f"策略收益率: {total_return_rate:.1f}%")
    print(f"策略相对BTC超额收益: {total_return_rate - btc_total_return:.1f}%")
else:
    print(f"\n=== BTC对比分析 ===")
    print("数据不足，无法计算相关性")

print("\n" + "="*60)
print("                        分析报告完成")
print("="*60)
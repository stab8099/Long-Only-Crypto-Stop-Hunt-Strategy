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
df['leave_time'] = pd.to_datetime(df['leave_time'])

# 初始资金和每次投入金额
initial_capital = 10.0  # 初始资金10元
investment_per_trade = 1.0  # 每次固定投入1元

# 计算每笔交易的收益率
def calculate_return(row):
    """计算每笔交易的收益率"""
    if row['entry_reason'] == 'long':
        # 做多：(出场价 - 入场价) / 入场价
        return (row['leave_price'] - row['entry_price']) / row['entry_price']
    else:  # short
        # 做空：(入场价 - 出场价) / 入场价
        return (row['entry_price'] - row['leave_price']) / row['entry_price']

# 计算每笔交易的收益率
df['return_rate'] = df.apply(calculate_return, axis=1)

# 计算每笔交易的实际收益（基于1元投入）
df['trade_profit'] = df['return_rate'] * investment_per_trade

# 计算累积资金
cumulative_capital = [initial_capital]
current_capital = initial_capital

for profit in df['trade_profit']:
    current_capital += profit
    cumulative_capital.append(current_capital)

# 创建累积资金DataFrame（包含初始点）
cumulative_df = pd.DataFrame({
    'time': [df['entry_time'].iloc[0]] + df['leave_time'].tolist(),
    'capital': cumulative_capital
})

# 计算累积收益
cumulative_df['cumulative_return'] = cumulative_df['capital'] - initial_capital

# 按月分组计算月度收益
df['month'] = df['leave_time'].dt.to_period('M')
monthly_returns = df.groupby('month')['trade_profit'].sum()

# 计算BTC月度价格涨幅
btc_df['month'] = btc_df.index.to_period('M')
btc_monthly = btc_df.groupby('month')['close'].agg(['first', 'last'])
btc_monthly['return_rate'] = (btc_monthly['last'] - btc_monthly['first']) / btc_monthly['first'] * 100

# 确保月度数据对齐
common_months = monthly_returns.index.intersection(btc_monthly.index)
monthly_returns = monthly_returns[common_months]
btc_monthly_returns = btc_monthly.loc[common_months, 'return_rate']

# 创建图形
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1], sharex=True)

# 上图：累积收益曲线
ax1.plot(cumulative_df['time'], cumulative_df['cumulative_return'], 
         color='blue', linewidth=2, label='累积收益')
ax1.fill_between(cumulative_df['time'], 0, cumulative_df['cumulative_return'].values, 
                 alpha=0.3, color='blue')
ax1.set_ylabel('累积收益（元）', fontsize=12)
ax1.set_title('BTCUSDT交易策略收益分析\n初始资金: 10元, 每次投入: 1元', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')

# 添加零线
ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=0.5)

# 计算一些统计信息
final_capital = cumulative_df['capital'].iloc[-1]
total_return = final_capital - initial_capital
total_return_rate = (final_capital - initial_capital) / initial_capital * 100
total_trades = len(df)
winning_trades = len(df[df['return_rate'] > 0])
win_rate = winning_trades / total_trades * 100

# 在图上添加统计信息
info_text = f'最终资金: {final_capital:.2f}元\n' \
            f'总收益: {total_return:.2f}元 ({total_return_rate:.1f}%)\n' \
            f'总交易次数: {total_trades}\n' \
            f'胜率: {win_rate:.1f}%'
ax1.text(0.02, 0.98, info_text, transform=ax1.transAxes, 
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
         verticalalignment='top', fontsize=10)

# 下图：月度收益柱状图 + BTC月度涨幅折线图
months = monthly_returns.index.to_timestamp()
colors = ['green' if x > 0 else 'red' for x in monthly_returns.values]
bars = ax2.bar(months, monthly_returns.values, width=20, color=colors, alpha=0.7, label='策略月度收益')

# 在柱状图上添加数值标签
for bar, value in zip(bars, monthly_returns.values):
    if value != 0:
        ax2.text(bar.get_x() + bar.get_width()/2, value, 
                f'{value:.2f}', ha='center', va='bottom' if value > 0 else 'top',
                fontsize=8)

# 创建第二个Y轴用于BTC涨幅
ax2_btc = ax2.twinx()

# 绘制BTC月度涨幅折线图
btc_line = ax2_btc.plot(months, btc_monthly_returns.values, 
                        color='orange', marker='o', markersize=6, 
                        linewidth=2, label='BTC月度涨幅', alpha=0.8)

# 在折线图上添加数值标签
for x, y in zip(months, btc_monthly_returns.values):
    ax2_btc.text(x, y + 0.5, f'{y:.1f}%', ha='center', va='bottom', 
                fontsize=8, color='orange', fontweight='bold')

# 设置Y轴标签
ax2.set_ylabel('策略月度收益（元）', fontsize=12)
ax2_btc.set_ylabel('BTC月度涨幅（%）', fontsize=12, color='orange')
ax2_btc.tick_params(axis='y', labelcolor='orange')

ax2.set_xlabel('时间', fontsize=12)
ax2.grid(True, alpha=0.3)
ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=0.5)
ax2_btc.axhline(y=0, color='orange', linestyle='--', alpha=0.3, linewidth=0.5)

# 合并图例
lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_btc.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

# 设置x轴日期格式
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)

# 调整布局
plt.tight_layout()

# 保存图形
plt.savefig('/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/trading_returns_analysis.png', dpi=300, bbox_inches='tight')
print("\n图形已保存至: /Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/trading_returns_analysis.png")

# 关闭图形以避免显示
plt.close()

# 打印详细统计信息
print("\n=== 交易统计信息 ===")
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

# 计算策略与BTC的相关性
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
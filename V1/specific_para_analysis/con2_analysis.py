import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']  # 用于正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用于正常显示负号

# 读取交易数据
csv_path = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/transactions_price/BTCUSDT_B20160_S1440_C1.0_optimized.csv'
df = pd.read_csv(csv_path)

# 检查数据
print(f"数据总行数: {len(df)}")
print(f"Taker Buy Ratio列数据范围: {df['taker_buy_ratio'].min():.6f} 到 {df['taker_buy_ratio'].max():.6f}")
print(f"Taker Buy Volume列数据范围: {df['taker_buy_volume'].min():.6f} 到 {df['taker_buy_volume'].max():.6f}")
print(f"盈亏金额列数据范围: {df['pnl_amount'].min():.6f} 到 {df['pnl_amount'].max():.6f}")

# 清理数据，移除任何包含NaN的行
clean_df = df.dropna(subset=['taker_buy_ratio', 'taker_buy_volume', 'pnl_amount'])
print(f"清理后数据行数: {len(clean_df)}")

# 提取需要的列
x_data = clean_df['taker_buy_ratio']  # X轴: Taker Buy Ratio
y_data = clean_df['taker_buy_volume']  # Y轴: Taker Buy Volume
pnl_data = clean_df['pnl_amount']  # 气泡大小和颜色: PNL

# 计算相关系数
correlation_xy, p_value_xy = pearsonr(x_data, y_data)
correlation_xpnl, p_value_xpnl = pearsonr(x_data, pnl_data)
correlation_ypnl, p_value_ypnl = pearsonr(y_data, pnl_data)

print(f"\n=== 相关性分析 ===")
print(f"Taker Buy Ratio 与 Taker Buy Volume 相关系数: {correlation_xy:.4f}, p值: {p_value_xy:.4f}")
print(f"Taker Buy Ratio 与 PNL 相关系数: {correlation_xpnl:.4f}, p值: {p_value_xpnl:.4f}")
print(f"Taker Buy Volume 与 PNL 相关系数: {correlation_ypnl:.4f}, p值: {p_value_ypnl:.4f}")

# 准备气泡图数据
# 气泡大小：使用PNL的绝对值，并进行缩放以便于显示
bubble_sizes = np.abs(pnl_data) * 10000  # 放大倍数以便于显示
bubble_sizes = np.clip(bubble_sizes, 10, 500)  # 限制气泡大小范围

# 颜色：绿色代表盈利，红色代表亏损
colors = ['green' if pnl >= 0 else 'red' for pnl in pnl_data]

# 创建气泡图
plt.figure(figsize=(14, 10))

# 分别绘制盈利和亏损的点，以便添加图例
profit_mask = pnl_data >= 0
loss_mask = pnl_data < 0

# 绘制盈利点（绿色）
if profit_mask.any():
    plt.scatter(x_data[profit_mask], y_data[profit_mask], 
                s=bubble_sizes[profit_mask], c='green', alpha=0.6, 
                edgecolors='black', linewidth=0.5, label='盈利交易')

# 绘制亏损点（红色）
if loss_mask.any():
    plt.scatter(x_data[loss_mask], y_data[loss_mask], 
                s=bubble_sizes[loss_mask], c='red', alpha=0.6, 
                edgecolors='black', linewidth=0.5, label='亏损交易')

# 设置图表标题和轴标签
plt.title('交易数据气泡图分析\n(X轴: Taker Buy Ratio, Y轴: Taker Buy Volume, 气泡大小: PNL绝对值)', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Taker Buy Ratio', fontsize=14)
plt.ylabel('Taker Buy Volume', fontsize=14)

# 添加网格
plt.grid(True, alpha=0.3)

# 添加红色虚线标记taker buy ratio = 0.5的位置
plt.axvline(x=0.5, color='red', linestyle='--', alpha=0.8, linewidth=2, 
            label='Taker Buy Ratio = 0.5')

# 添加图例
plt.legend(loc='upper right', fontsize=12)

# 添加说明文字
plt.figtext(0.02, 0.02, 
            f'气泡大小代表PNL绝对值\n'
            f'绿色=盈利, 红色=亏损\n'
            f'总交易数: {len(clean_df)}\n'
            f'盈利交易: {profit_mask.sum()}\n'
            f'亏损交易: {loss_mask.sum()}',
            fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))

# 调整布局
plt.tight_layout()

# 保存图片
output_path = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/specific_para_analysis/con2_analysis_plot.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n图表已保存到: {output_path}")

# 显示图表
plt.show()

# 输出详细统计信息
print("\n=== 数据统计信息 ===")
print(f"Taker Buy Ratio统计:")
print(f"  均值: {x_data.mean():.6f}")
print(f"  标准差: {x_data.std():.6f}")
print(f"  最小值: {x_data.min():.6f}")
print(f"  最大值: {x_data.max():.6f}")

print(f"\nTaker Buy Volume统计:")
print(f"  均值: {y_data.mean():.6f}")
print(f"  标准差: {y_data.std():.6f}")
print(f"  最小值: {y_data.min():.6f}")
print(f"  最大值: {y_data.max():.6f}")

print(f"\nPNL Amount统计:")
print(f"  均值: {pnl_data.mean():.6f}")
print(f"  标准差: {pnl_data.std():.6f}")
print(f"  最小值: {pnl_data.min():.6f}")
print(f"  最大值: {pnl_data.max():.6f}")
print(f"  盈利交易占比: {(pnl_data >= 0).mean()*100:.2f}%")
print(f"  亏损交易占比: {(pnl_data < 0).mean()*100:.2f}%")

print(f"\n=== 分析总结 ===")
print(f"该气泡图展示了交易数据中Taker Buy Ratio与Taker Buy Volume的关系，")
print(f"以及每笔交易的盈亏情况。气泡大小反映了盈亏金额的大小，")
print(f"颜色区分了盈利（绿色）和亏损（红色）交易。")
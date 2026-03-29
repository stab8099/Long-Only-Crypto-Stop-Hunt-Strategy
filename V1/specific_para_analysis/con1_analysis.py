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
print(f"盈亏金额列数据范围: {df['pnl_amount'].min():.6f} 到 {df['pnl_amount'].max():.6f}")
print(f"con1_price_change_ratio列数据范围: {df['con1_price_change_ratio'].min():.6f} 到 {df['con1_price_change_ratio'].max():.6f}")

# 清理数据，移除任何包含NaN的行
clean_df = df.dropna(subset=['pnl_amount', 'con1_price_change_ratio'])
print(f"清理后数据行数: {len(clean_df)}")

# 提取需要的列
x_data = clean_df['pnl_amount']  # 盈亏金额
y_data = clean_df['con1_price_change_ratio']  # con1价格变化比率

# 计算相关系数
correlation, p_value = pearsonr(x_data, y_data)
print(f"相关系数: {correlation:.4f}, p值: {p_value:.4f}")

# 创建散点图
plt.figure(figsize=(12, 8))
plt.scatter(x_data, y_data, alpha=0.6, s=30, c='blue', edgecolors='black', linewidth=0.5)

# 设置图表标题和轴标签
plt.title(f'交易盈亏金额 与 con1_price_change_ratio 关系图\n相关系数: {correlation:.4f}', fontsize=14, fontweight='bold')
plt.xlabel('盈亏金额 (pnl_amount)', fontsize=12)
plt.ylabel('con1_price_change_ratio', fontsize=12)

# 添加网格
plt.grid(True, alpha=0.3)

# 添加零线
plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=1)
plt.axvline(x=0, color='red', linestyle='--', alpha=0.7, linewidth=1)

# 添加趋势线
z = np.polyfit(x_data, y_data, 1)
p = np.poly1d(z)
plt.plot(x_data, p(x_data), "r--", alpha=0.8, linewidth=2, label=f'趋势线: y={z[0]:.4f}x+{z[1]:.4f}')

# 添加图例
plt.legend()

# 调整布局
plt.tight_layout()

# 保存图片
output_path = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/specific_para_analysis/con1_analysis_plot.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"图表已保存到: {output_path}")

# 显示图表
plt.show()

# 输出统计信息
print("\n=== 数据统计信息 ===")
print(f"盈亏金额统计:")
print(f"  均值: {x_data.mean():.6f}")
print(f"  标准差: {x_data.std():.6f}")
print(f"  最小值: {x_data.min():.6f}")
print(f"  最大值: {x_data.max():.6f}")

print(f"\ncon1_price_change_ratio统计:")
print(f"  均值: {y_data.mean():.6f}")
print(f"  标准差: {y_data.std():.6f}")
print(f"  最小值: {y_data.min():.6f}")
print(f"  最大值: {y_data.max():.6f}")
#!/usr/bin/env python3
"""
Stop Hunt策略可视化模块
实现分币种的累积收益曲线绘制，包含训练/测试集分割线
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, List, Tuple
import os
from config import (
    CHART_CONFIG, 
    FONT_CONFIG, 
    TEST_SET_START_DATE, 
    SUPPORTED_CRYPTOS,
    WINDOW_COMBINATIONS
)

# 设置中文字体
for key, value in FONT_CONFIG.items():
    plt.rcParams[key] = value

def plot_single_crypto_results(results: Dict, crypto: str, save_path: str = None) -> None:
    """
    绘制单个加密货币的累积收益曲线对比图
    
    Args:
        results: 回测结果字典 {param_string: (train_returns, test_returns, train_perf, test_perf)}
        crypto: 加密货币代码
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=CHART_CONFIG['figsize'])
    
    # 颜色映射
    colors = plt.cm.get_cmap(CHART_CONFIG['colors'])(np.linspace(0, 1, len(results)))
    
    legend_entries = []
    split_line_added = False
    
    for i, (param_str, result_data) in enumerate(results.items()):
        train_returns, test_returns, train_perf, test_perf = result_data
        
        # 检查是否有有效数据
        if len(train_returns) == 0 and len(test_returns) == 0:
            continue
            
        # 计算累积收益
        cum_returns_combined = pd.Series(dtype=float)
        
        # 添加训练集数据
        if len(train_returns) > 0:
            train_cum = (1 + train_returns).cumprod()
            cum_returns_combined = pd.concat([cum_returns_combined, train_cum])
        
        # 添加测试集数据
        if len(test_returns) > 0:
            test_cum = (1 + test_returns).cumprod()
            if len(train_returns) > 0:
                # 确保测试集从训练集的最后一个值开始
                test_cum = test_cum * train_cum.iloc[-1]
            cum_returns_combined = pd.concat([cum_returns_combined, test_cum])
        
        # 绘制完整曲线
        if len(cum_returns_combined) > 0:
            ax.plot(cum_returns_combined.index, cum_returns_combined.values,
                   color=colors[i], alpha=0.7, linewidth=1.5,
                   label=f"{param_str} (训练:{train_perf.get('total_return', 0):.1%}, 测试:{test_perf.get('total_return', 0):.1%})")
            
            # 添加训练/测试集分割线（只添加一次）
            if not split_line_added and len(train_returns) > 0 and len(test_returns) > 0:
                ax.axvline(x=pd.to_datetime(TEST_SET_START_DATE), 
                          color=CHART_CONFIG['train_test_split_color'],
                          linestyle=CHART_CONFIG['train_test_split_linestyle'],
                          alpha=CHART_CONFIG['train_test_split_alpha'],
                          linewidth=CHART_CONFIG['train_test_split_linewidth'],
                          label=f'测试集开始 ({TEST_SET_START_DATE})')
                split_line_added = True
            
            legend_entries.append((param_str, train_perf, test_perf))
    
    # 设置图表标题和标签
    ax.set_title(f'Stop Hunt策略 - {crypto} 累积收益对比', 
                fontsize=CHART_CONFIG['title_fontsize'], fontweight='bold')
    ax.set_xlabel('时间', fontsize=CHART_CONFIG['label_fontsize'])
    ax.set_ylabel('累积收益', fontsize=CHART_CONFIG['label_fontsize'])
    
    # 格式化x轴
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    
    # 添加网格
    ax.grid(True, alpha=CHART_CONFIG['grid_alpha'])
    
    # 添加基准线
    ax.axhline(y=1, color='black', linestyle='--', alpha=0.5, label='基准线 (0%收益)')
    
    # 设置图例
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
             fontsize=CHART_CONFIG['legend_fontsize'])
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"{crypto} 图表已保存: {save_path}")
    
    plt.show()

def plot_performance_comparison_table(all_results: Dict, save_path: str = None) -> None:
    """
    绘制性能对比表格
    
    Args:
        all_results: 所有币种的回测结果 {crypto: {param_string: (train_returns, test_returns, train_perf, test_perf)}}
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # 准备表格数据
    table_data = []
    
    for crypto in SUPPORTED_CRYPTOS:
        if crypto not in all_results:
            continue
            
        results = all_results[crypto]
        
        for param_str, result_data in results.items():
            train_returns, test_returns, train_perf, test_perf = result_data
            
            table_data.append({
                '币种': crypto,
                '参数组合': param_str[:40] + "..." if len(param_str) > 40 else param_str,
                '训练集收益': f"{train_perf.get('total_return', 0):.2%}",
                '测试集收益': f"{test_perf.get('total_return', 0):.2%}",
                '训练集夏普': f"{train_perf.get('sharpe_ratio', 0):.2f}",
                '测试集夏普': f"{test_perf.get('sharpe_ratio', 0):.2f}",
                '训练集回撤': f"{train_perf.get('max_drawdown', 0):.2%}",
                '测试集回撤': f"{test_perf.get('max_drawdown', 0):.2%}"
            })
    
    if table_data:
        # 转换为DataFrame
        df_table = pd.DataFrame(table_data)
        
        # 按训练集收益排序
        df_table['训练集收益_数值'] = [float(x.strip('%'))/100 for x in df_table['训练集收益']]
        df_table = df_table.sort_values(['币种', '训练集收益_数值'], ascending=[True, False])
        df_table = df_table.drop('训练集收益_数值', axis=1)
        
        # 创建表格
        ax.axis('tight')
        ax.axis('off')
        
        table = ax.table(cellText=df_table.values,
                        colLabels=df_table.columns,
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.08, 0.25, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])
        
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.2, 1.5)
        
        # 设置表格样式
        for i in range(len(df_table.columns)):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # 为不同币种设置不同的背景色
        crypto_colors = {'BTC': '#FFF3E0', 'ETH': '#E8F5E8', 'SOL': '#F3E5F5'}
        for i, row in df_table.iterrows():
            crypto = row['币种']
            color = crypto_colors.get(crypto, '#FFFFFF')
            for j in range(len(df_table.columns)):
                table[(i+1, j)].set_facecolor(color)
        
        plt.title('Stop Hunt策略 - 跨币种性能对比表', 
                 fontsize=CHART_CONFIG['title_fontsize'], fontweight='bold', pad=20)
        
        # 保存图片
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"性能对比表已保存: {save_path}")
        
        plt.show()

def create_summary_visualization(all_results: Dict, results_dir: str) -> None:
    """
    创建汇总可视化
    
    Args:
        all_results: 所有币种的回测结果
        results_dir: 结果保存目录
    """
    # 确保结果目录存在
    os.makedirs(results_dir, exist_ok=True)
    
    # 为每个币种创建单独的图表
    for crypto in SUPPORTED_CRYPTOS:
        if crypto in all_results and len(all_results[crypto]) > 0:
            save_path = os.path.join(results_dir, f"{crypto.lower()}_cumulative_returns.png")
            plot_single_crypto_results(all_results[crypto], crypto, save_path)
    
    # 创建性能对比表
    comparison_save_path = os.path.join(results_dir, "performance_comparison_table.png")
    plot_performance_comparison_table(all_results, comparison_save_path)

def print_results_summary(all_results: Dict) -> None:
    """
    打印结果摘要
    
    Args:
        all_results: 所有币种的回测结果
    """
    print("\n" + "=" * 100)
    print("Stop Hunt策略 - 跨币种回测结果摘要")
    print("=" * 100)
    
    for crypto in SUPPORTED_CRYPTOS:
        if crypto not in all_results or len(all_results[crypto]) == 0:
            print(f"\n{crypto}: 无有效结果")
            continue
            
        print(f"\n{crypto} 回测结果:")
        print("-" * 80)
        
        results = all_results[crypto]
        
        # 计算最佳参数组合
        best_train_return = -float('inf')
        best_test_return = -float('inf')
        best_train_param = None
        best_test_param = None
        
        for param_str, result_data in results.items():
            train_returns, test_returns, train_perf, test_perf = result_data
            
            train_return = train_perf.get('total_return', 0)
            test_return = test_perf.get('total_return', 0)
            
            if train_return > best_train_return:
                best_train_return = train_return
                best_train_param = param_str
            
            if test_return > best_test_return:
                best_test_return = test_return
                best_test_param = param_str
            
            print(f"参数: {param_str}")
            print(f"  训练集 - 收益: {train_return:.2%}, 夏普: {train_perf.get('sharpe_ratio', 0):.2f}, 回撤: {train_perf.get('max_drawdown', 0):.2%}")
            print(f"  测试集 - 收益: {test_return:.2%}, 夏普: {test_perf.get('sharpe_ratio', 0):.2f}, 回撤: {test_perf.get('max_drawdown', 0):.2%}")
            print()
        
        # 显示最佳参数组合
        if best_train_param:
            print(f"最佳训练集参数: {best_train_param} (收益: {best_train_return:.2%})")
        if best_test_param:
            print(f"最佳测试集参数: {best_test_param} (收益: {best_test_return:.2%})")
    
    print("\n" + "=" * 100)

if __name__ == "__main__":
    print("Stop Hunt策略可视化模块已加载")
    print("主要功能:")
    print("1. plot_single_crypto_results() - 绘制单币种累积收益对比")
    print("2. plot_performance_comparison_table() - 绘制性能对比表")
    print("3. create_summary_visualization() - 创建汇总可视化")
    print("4. print_results_summary() - 打印结果摘要")
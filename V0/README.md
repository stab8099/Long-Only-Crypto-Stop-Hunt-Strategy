# Stop Hunt策略回测框架

## 概述

这是一个完整的Stop Hunt策略回测框架，将原始伪代码转换为可执行的策略代码，支持参数化配置和批量回测。

## 文件结构

```
strategy-Stop_Hunt-V0/
├── strategy.py              # 策略核心逻辑（重构后）
├── utils.py                 # 工具函数（参数解析、数据加载等）
├── backtest_runner.py       # 批量回测主程序
├── demo_backtest.py         # 演示回测（少量参数组合）
├── test_strategy.py         # 策略功能测试
├── params.txt               # 参数配置文件
├── data_preprocessor.py     # 数据预处理脚本
├── data_validator.py        # 数据验证脚本
├── dataset/                 # 数据文件目录
│   ├── BTCUSDT_SPOT_1m.h5   # 1分钟数据
│   ├── BTCUSDT_SPOT_5m.h5   # 5分钟数据
│   ├── ...                  # 其他时间周期数据
│   └── BTCUSDT_SPOT_21600m.h5
└── results/                 # 回测结果目录
    └── (生成的图表和报告)
```

## 核心功能

### 1. 策略逻辑 (strategy.py)

完整实现了Stop Hunt策略的所有入场和出场条件：

**入场条件（多单）:**
- Condition 1: 小周期最低价低于大周期最低价
- Condition 2: 价格相对最低点出现回涨
- Condition 3: 小周期交易量剧增
- Condition 4: Taker Buy占比高
- Condition 5: CVD背离信号

**出场条件:**
- 动量触发式出场（成交量高潮 + Taker比例 + 止损）

### 2. 参数管理 (utils.py)

- 自动解析params.txt配置文件
- 生成所有有效参数组合
- 验证参数约束条件
- 数据加载和性能计算

### 3. 回测引擎

- 事件驱动的回测循环
- 支持批量参数测试
- 累积收益曲线对比可视化

## 使用方法

### 快速演示

```bash
# 运行演示回测（3个参数组合）
python demo_backtest.py
```

### 测试策略功能

```bash
# 测试策略是否正常工作
python test_strategy.py
```

### 参数解析测试

```bash
# 查看参数解析结果
python utils.py
```

### 完整批量回测

```bash
# 运行所有参数组合（注意：参数组合数量巨大）
python backtest_runner.py
```

## 参数配置

编辑 `params.txt` 文件来设置参数范围：

```
window_B: 10, 30, 60, 240, 720, 1440, 4320, 10800, 21600
window_S: 1, 2, 3, 4, 5, 10, 15, 30, 60, 720&能被window_B整除
rebound_threshold: 0.005, 0.007, 0.01, 0.02, 0.03
volume_lookback_period: 1, 2, 3, 5, 10 & 小于window_S
volume_multiplier: 1.3, 1.6, 2, 2.5, 3
taker_buy_ratio_threshold: 0.7, 0.75, 0.8, 0.85, 0.9
```

## 输出结果

### 1. 累积收益对比图

- 多条曲线显示不同参数组合的表现
- 图例包含关键参数和总收益率
- 自动保存为PNG文件

### 2. 性能指标表

- 总收益率
- 年化收益率  
- 夏普比率
- 最大回撤
- 交易次数

## 注意事项

1. **参数组合数量巨大**: 完整的参数组合超过1400万个，建议先用demo_backtest.py测试

2. **策略严格性**: Stop Hunt策略条件较严格，可能在某些市场环境下信号较少

3. **计算时间**: 大量参数组合的回测需要较长时间，建议分批进行

4. **内存使用**: 同时加载多个时间周期的数据会占用较多内存

## 自定义开发

### 修改策略逻辑

编辑 `strategy.py` 中的入场和出场条件函数：

- `check_long_entry_conditions()`
- `check_short_entry_conditions()`  
- `check_exit_conditions()`

### 添加新参数

1. 在 `params.txt` 中添加新参数
2. 在 `strategy.py` 中使用新参数
3. 在 `utils.py` 中添加参数验证逻辑

### 修改可视化

编辑 `backtest_runner.py` 中的 `plot_cumulative_returns_comparison()` 函数。

## 数据要求

数据文件必须包含以下字段：
- OHLCV基础数据
- taker_buy_volume, taker_sell_volume
- CVD (累积成交量差值)
- high_timestamp, low_timestamp (最高价/最低价时间戳)

## 故障排除

### 常见问题

1. **无交易信号**: 调整参数阈值或扩大测试时间范围
2. **数据加载失败**: 检查dataset目录中的H5文件是否完整
3. **参数验证失败**: 确保参数满足约束条件（如window_S < window_B）

### 调试模式

在策略函数中添加打印语句来跟踪条件检查：

```python
print(f"Condition1: {condition1}, Condition2: {condition2}, ...")
```
# 香港热浪期间的建筑能源韧性

[English](README.md) · [计算方法与数据](revision/README.md) · [数据获取](docs/DATA_AVAILABILITY.md)

建筑能源韧性指数（BERI）综合评价额定供冷、降容供冷、停电 24 小时和恢复供电后四个阶段的表现。研究比较了 650 种代表性建筑设计在八场历史热浪下的表现，利用各阶段评分识别建筑热保护能力的薄弱环节。

## 复算主要结果

使用 Python 3.11 或以上版本，在仓库根目录执行以下命令。

```bash
python -m pip install numpy pandas
python -B revision/reproduce.py
```

程序根据各阶段模拟结果复算 BERI，核对持续低评分设计、最薄弱阶段的变化和 2022 年的建筑单元评分，并利用每 15 分钟的房间温度及模拟在场人数复核[住宅热暴露对照表](revision/Source_data/Figure_source_data/residential_exposure.csv)。单独核对热暴露可运行 `python -B revision/residential_exposure.py`。

## 热暴露指标

建筑 DH32 采用房间面积权重。住宅人口热暴露按客厅和卧室的在场人数加权，逐时段累计室温超过 32 °C 的幅度与持续时间的乘积。人均热暴露以 K·h 表示，总负担以人·K·h 表示。四场热浪具备全部 480 种住宅设计的完整停电轨迹，可用于两种方法的对照。

## 其他工作流

- [分析指南](revision/README.md)介绍跨事件排序稳定性、敏感性分析、完整项目迁移和本地复算。
- [EnergyPlus 复算](revision/REPLAY.md)需要本地模型输入、轨迹归档和 Windows 运行环境。
- [早期版本](docs/GETTING_STARTED.md)介绍 `result/`、`plot/` 和 `output/` 中独立保留的数据、绘图程序和图片。这些内容采用早期的建筑清单和热暴露定义。

代码采用 [MIT 许可](LICENSE)。第三方数据及其衍生资料遵循[提供方的使用条款](docs/SOURCE_AND_LICENSES.csv)。

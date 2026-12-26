# Revised heatwave resilience assessment

Run python -B revision/reproduce.py from the repository root with Python 3.11+, pandas and NumPy. This checks file hashes, recomputes four scores and BERI from eligible design-event aggregates and checks persistent low scores and changes in the weakest stage. Pairwise overlap averages all 28 event pairs. Stability tables use leave-one-event-out comparisons.

Source_data/Figure_source_data/stages207.csv contains 650 designs across eight events. R denotes residential designs and B commercial designs. The design key is pid, floor, slot and arm. Area and household weights are separate. B and B+dB are rated and reduced-capacity thermal deficits over requested hours H. DH32 and S are outage and restoration deficits over Hocc and hR respectively. Each stage uses 1/(1+D/1 K) with D in kelvin. A complete four_local score averages N, C, O and R. Missing scores remain missing.

scores.csv.gz in the same folder contains only use class, five model scores, DH32 and occupied outage hours for 215,610 eligible 2022 components, sorted without identifiers, geometry or population. The local analysis reads stock85.parquet when present.

For detailed tables install SciPy and run the following from the repository root. Scripts write derived tables next to the scripts.

    python -B revision/Research_analysis/BERI218/audit.py
    python -B revision/Research_analysis/BERI218/same_stage.py
    python -B revision/Research_analysis/Screening217/check.py
    python -B revision/Research_analysis/Screening217/verify.py

This release reproduces downstream analyses from simulation aggregates. Full solver replay, geographical joins, meter comparisons and document assembly require local archives. The local migration guide is LOCAL.md.

## EnergyPlus input replay

Use [REPLAY.md](REPLAY.md) for the portable solver entry, case inventory, input checks and output isolation. Full replay needs the local archives and the bundled Windows engine.

## 换机核验定稿实验

从代码目录执行。完整核验需要保留两个项目文件夹原名和本地未纳入 Git 的内容，另带上整个 HK-Heatwave-Backup（含 inventory.jsonl、历史 attempts 和 R1_203_Overflow）。可将备份放在代码目录的同级，放在其他位置时在命令末尾添加 `--backup "实际备份目录"`。选用较短的 Windows 本地路径，启用长路径支持，保留原始数据、归档及其相对目录。仅运行可信项目副本中的脚本。

在 Windows x64 上使用两个 Python 环境。地理环境用根目录的 environment.lock.yml 创建。主环境使用 Python 3.13 和 revision/requirements.txt。图 1 依赖桌面版 PowerPoint，所有图片使用 Times New Roman。以下命令在已激活主环境的 PowerShell 中运行。

    conda env create -f environment.lock.yml
    python -m pip install -r revision/requirements.txt
    $geo = conda run -n hk-heatwave-repro python -c "import sys; print(sys.executable)"
    python -B revision/verify_chain.py --geo-python ($geo | Where-Object { $_.Trim() } | Select-Object -Last 1)

核验按以下顺序执行，出错即停，不调用 EnergyPlus。各阶段可以独立运行。单独运行时，如备份放在其他位置，先设置环境变量 HK_HEATWAVE_BACKUP。地理环境用于前三步和部分绘图。检查使用临时目录或内存，保留原始求解和定稿文件。

| 入口 | 核验范围 |
|---|---|
| src/check_inputs.py --full-local | 原稿锁、归档及文件统计。分盘时逐一验证迁移清单与 92,512 个文件的 SHA-256，重复副本只计一次。 |
| stock_check.py | 从建筑和人口数据重建存量、人口、原型及两张模型输入表。仅执行准备输入分支。 |
| upstream_check.py | 检查 19 个来源位置、21 个直接输入摘要，重建 13 张准备表、5 张存量表、17 个 EPW 和事件日程。 |
| replay.py verify | 检查引擎及定稿实验清单的 15,650 组物理输入，包括反馈各轮。 |
| regenerate.py | 用归档模型函数和行为数据重建 14,841 组基础输入，逐键比对 IDF、年度日程、天气与引擎组成的指纹。保留历史无混合占用的两态规则。 |
| feedback_check.py | 从原 SQL 复算五区逐轮热量、日与子步误差、回热日程及停止条件。办公先导新增 10 次，2022 年 74 组新增 799 次，另有两组复用初始状态。63 组合格、11 组隔离。 |
| results_check.py | 核验 120 份年度序列、住宅配对汇总、商业反馈配对和全部 5,200 行分项、缺评与 BERI。 |
| map_check.py、reproduce.py | 逐场比对八张构件评分表，复核八场中位数及定稿统计。 |
| figures_check.py --geo-python 路径 | 在临时副本从绘图数据和 Fig1.pptx 导出正文 9 图、补充材料 22 图。比对 PNG 的 RGB 像素和 PDF 文件名集合。 |
| Internal_review/verify.py | 使用本地定稿文档和 PDF 核对图件、审稿意见及引文位置。 |

### 复现边界

这是分段回放。各段与对应的冻结输入或输出比对，下一段仍读原有归档。需要保存小时气象锚定表、建筑构件映射、行为参数、历次求解 SQL、住宅及商业配对表、实测资料和绘图源表。来源位置检查只确认文件或非空目录存在。已核对的直接输入另有摘要校验。部分历史中间表仍作为起点，未从最上游观测重建所有派生表，也未逐份从 SQL 重建全部常规工况配对。跨机字体、Office 与渲染库可能引起像素差异。PDF 不比较二进制内容。

实际求解入口见 [REPLAY.md](REPLAY.md)。该入口使用冻结输入。反馈核验以归档 SQL 为依据，不能将新求解结果自动送入下一轮或替换定稿结果。

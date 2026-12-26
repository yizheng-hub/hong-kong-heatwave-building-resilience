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

## Windows 一键迁移

在装有 Python 3.11 或以上版本的 Windows 电脑上双击代码目录下的 [Migrate.cmd](../Migrate.cmd)。复制和核验只用 Python 标准库。先关闭文档、Git 同步及其他可能写入源目录的程序。选择一个独立的目标根目录，例如 `E:\HK`。保留两个项目文件夹和 `HK-Heatwave-Backup` 的原名。备份可与代码目录同级，或在提示时指定其实际位置。

| 选择 | 功能 |
|---|---|
| 1 | 一次复制代码、手稿和备份 |
| 2、3 | 分开复制项目和备份，适合分两趟运输 |
| 4 | 在新电脑上核验两批，输入最终根目录 |
| 5、6 | 只核验项目或备份 |

复制包含隐藏文件、.git 和空目录。程序检查源与目标重叠、目录链接和可用容量，按目标卷分配单位估算空间。每个文件先写临时副本，回读比对 SHA-256 后再归档。断点后重新选择相同操作和目标，已完成且内容一致的文件可复用。遇到同名冲突、清单不一致或多余文件时停止，不覆盖或删除原件。需更新的快照请用新目标目录。复制的是目录结构和文件内容，权限、备用数据流及系统设置不在核验范围。

请保留目标根目录的 `SHA256-project.jsonl` 和 `SHA256-backup.jsonl`。分两趟时将各批目录及相应清单一同带到新电脑，先分别核验，合并后选 4。若通过中转盘再次复制，可在中转盘运行脚本复制项目，在新电脑运行脚本并用选项 3 指定中转盘上的备份源。最终两份清单应与最初生成的清单一致。核验时保持副本原样，先核验再运行科研分析。出现 FAILED 时保留源盘。脚本不格式化硬盘，也不启动 EnergyPlus。

PowerShell 示例（从代码目录运行）。plan 仅扫描及估算空间，可创建空目标目录。

    .\Migrate.cmd plan E:\HK --backup D:\HK-Heatwave-Backup
    .\Migrate.cmd copy E:\HK --backup D:\HK-Heatwave-Backup
    .\Migrate.cmd verify E:\HK

分批追加 `--part project` 或 `--part backup`。迁移程序使用 Windows 扩展长度路径。第三方软件仍可能限制路径长度，建议短根目录。地理处理及绘图核验从指定解释器的环境目录查找 GDAL 和 PROJ 数据文件，仅配置当前进程及其子进程。缺少 header.dxf 或 proj.db 时按下方说明重建地理环境。文件核验独立于科研复现核验。

## 换机核验定稿实验

从代码目录执行。完整核验需要保留两个项目文件夹原名和本地未纳入 Git 的内容，另带上整个 HK-Heatwave-Backup（含 inventory.jsonl、历史 attempts 和 R1_203_Overflow）。可将备份放在代码目录的同级，放在其他位置时在命令末尾添加 `--backup "实际备份目录"`。选用较短的 Windows 本地路径，启用长路径支持，保留原始数据、归档及其相对目录。仅运行可信项目副本中的脚本。

在 Windows x64 上使用两个 Python 环境。地理环境用根目录的 environment.lock.yml 创建。主环境使用 Python 3.13 和 revision/requirements.txt。图 1 依赖桌面版 PowerPoint，所有图片使用 Times New Roman。以下命令在已激活主环境的 PowerShell 中运行。

    conda env create -f environment.lock.yml
    python -m pip install -r revision/requirements.txt
    $geo = conda run -n hk-heatwave-repro python -c "import sys; print(sys.executable)"
    $geo = ($geo | Where-Object { $_.Trim() } | Select-Object -Last 1).Trim()
    python -B revision/verify_chain.py --geo-python $geo

核验按以下顺序执行，出错即停，不调用 EnergyPlus。各阶段可以独立运行。单独运行时，如备份放在其他位置，先设置环境变量 HK_HEATWAVE_BACKUP。地理环境用于输入准备、空间映射和部分绘图。检查使用临时目录或内存，保留原始求解和定稿文件。

| 入口 | 核验范围 |
|---|---|
| src/check_inputs.py --full-local | 原稿锁、归档及文件统计。分盘时逐一验证迁移清单与 92,512 个文件的 SHA-256，重复副本只计一次。 |
| stock_check.py | 从建筑和人口数据重建存量、人口、原型及两张模型输入表。将新生成的建筑和模型表传给 upstream_check.py。 |
| upstream_check.py | 从 NASA 小时缓存、HKO 日值、PolyU 气象缓存及 WRF 网格重建八场小时气象、全年 8,760 小时和建筑网格及构件映射。检查 19 个来源位置、21 个直接输入摘要，重建 13 张准备表、5 张存量表、17 个 EPW 和事件日程。 |
| spatial_inputs.py | 从 HKBFETD v2、几何及用途证据重建用途分类、分层面积、样本范围和 217,308 个构件的足迹及空间关联。 |
| replay.py verify | 检查引擎及定稿实验清单的 15,666 组物理输入，包括反馈各轮。 |
| regenerate.py | 用归档模型函数和行为数据重建 14,857 组基础输入，逐键比对 IDF、年度日程、天气与引擎组成的指纹。保留历史无混合占用的两态规则。 |
| continue_feedback.py verify、check_restart.py | 从原 SQL 复算五区逐轮热量、日与子步误差、回热日程及停止条件。办公先导新增 10 次，2022 年 74 组新增 799 次，另有两组复用初始状态。63 组合格、11 组隔离。 |
| results_check.py | 核验 120 份年度序列。pair_inputs.py 从已验收轨迹重算住宅和商业配对表，接入商业反馈和全部 5,200 行分项、缺评与 BERI。 |
| map_check.py、reproduce.py | 逐场比对八张构件评分表，复核八场中位数及定稿统计。 |
| figures_check.py --geo-python 路径 --results 重建结果目录 | 在临时副本从绘图数据和 Fig1.pptx 导出正文 9 图、补充材料 22 图。比对 PNG 的 RGB 像素和 PDF 文件名集合。 |
| Internal_review/verify.py | 使用本地定稿文档和 PDF 核对图件、审稿意见及引文位置。 |

### 复现边界

保留定稿的事件选取、行为参数、用途与设施证据、人工复核和隔离决定。各阶段在临时目录重建表并与归档比对。生成模拟输入时使用已核对的存量与气象归档。无求解核验用已保存的时间序列、反馈 SQL 和收据，从配对到评分、空间汇总和绘图传递重建结果。辅助绘图数据、实测对照、地图底图和框架图仍需随项目迁移。PDF 只比对文件名集合，跨机字体、Office 与渲染库可能引起像素差异。

如需保存重建的配对表、年度表、反馈表、评分和地图，使用下列命令，指定尚不存在的目录。实际求解及自动接续见 [REPLAY.md](REPLAY.md)。

    python -B revision/results_check.py --output ../rebuilt_tables
    python -B revision/figures_check.py --geo-python $geo --results ../rebuilt_tables

# Building energy resilience and residential heat exposure

From the repository root, use Python 3.11 or later with NumPy and pandas.

    python -B revision/reproduce.py

The script verifies the simulation aggregates, recalculates stage scores and BERI, checks persistent low scores and identifies changes in the weakest stage. Its pairwise overlap summarises all 28 event pairs. The stability analysis in the detailed tables compares each event with the median of the other seven.

## Design comparisons across heatwaves (Sections 3.4–3.7 and S15–S16)

    python -B revision/Research_analysis/BERI218/cross_event_checks.py

The script uses the published stage summaries and `Source_data/Figure_source_data/supplementary_design_cases.csv.gz`. It checks the eight-event rankings, the four additional heatwaves in Table S17, household routines, outage schedules and cooling capacity. It reads summary data only and requires no EnergyPlus runs.

The matched comparison uses the same housing type, floor position and household group with an absolute difference in unrounded BERI of at most 0.005. Fig. 6c uses a separate comparison based on scores rounded to three decimals. Table S17 uses the same 59 designs for both historical rankings and shares the six places equally among seven tied designs in the grouped ranking.

## Building and neighbourhood results (Sections 3.3–3.5)

    python -B revision/resilience_profiles.py
    python -B revision/Source_data/Plotting_code/Fig6.py

The first command calculates component quartiles and weakest stages, neighbourhood means, the shares of residents and exposure in the lowest-scoring tenth of residential floor area, the equal-area comparisons in Table S5c and floor contrasts in Table S5d. The second draws Fig. 6 as PNG and PDF with Matplotlib. Use Times New Roman for the published typography. Panel c uses two illustrative pairs of residential designs. The pair count uses **all** 480 residential designs, counting each unordered pair within a three-decimal BERI group once.

The eight events have 313 residential and 68 commercial designs with four scores in every event. In the 2022 event, 480 residential and 159 commercial designs have four scores. The grouped file area_profiles.csv combines components with the same use, neighbourhood and stage profile at ten decimal places. It gives counts, gross floor area in square metres, rated electricity in kWh, allocated residents and person-degree-hours. The comparison uses the fractional share of each tied area at the selection boundary. The full stock and the scored stock have different denominators. The windows.csv file gives whole-window electricity intensities and scored-area means.

For a local check of the grouped file, the two market areas and Moran’s I, add --local followed by the directory containing the corresponding stock85.parquet, atlas207_pid.parquet, footprints.parquet and housing_market_areas.geoparquet. This requires PyArrow, Shapely 2 and pyproj. Individual geographical records are excluded from this release.

The legends in Fig. 5 identify building uses, the 15-minute power curves and three quantities mapped for each neighbourhood. To draw Figs. 4 and 5 from the local spatial archive, supply the folder containing the matching stock, building footprints, roads, housing market areas, use assignments, neighbourhood power series and windows table. Use the same release of all inputs. The local figure check assembles these in a temporary folder.

    python -B revision/Source_data/Plotting_code/Fig4_5.py PATH_TO_SPATIAL_ARCHIVE

## Residential electricity comparisons (Section 3.2)

    python -B revision/Source_data/Plotting_code/Fig3_6.py

Fig. 3 uses aggregate monthly shares, seasonal household electricity (kWh per day) and hourly CVRMSE (%) for three staff housing supplies. The plotted summaries contain no individual meter readings. The household field comparison uses the seasonal totals and cooling shares in Table S2.

## Stage profiles, cooling service and recovery (Sections 3.5–3.7)

    python -B revision/stage_diagnostics.py
    python -B revision/Source_data/Plotting_code/Fig7.py
    python -B revision/Source_data/Plotting_code/Fig8.py
    python -B revision/Source_data/Plotting_code/S3_17.py --published

The plots use the published simulation summaries and write PNG and PDF files to `revision/Source_data/Rendered`. Fig. 7 also accepts an output directory. Use Matplotlib and Times New Roman for the published layout. The `--published` option draws Figs. S8, S10 and S15 from the files in this repository. Running the full supplementary series requires the local archive.

* **Figs. 8 and S10.** `power_2022.csv` contains simulated housing and commercial power in MW at 15-minute intervals in Hong Kong time. `power_differences.csv` reports reduced minus rated power at the rated peak (`delta_at_N`) and the largest simultaneous increase (`max_sync`) in MW. Panel S10b subtracts the two independent peaks in `event_demand.csv`.
* **Fig. S8.** For each event and use, the bars bound the area-weighted mean by assigning zero or one to each missing stage. The dots use complete designs only.
* **Fig. S15.** The script draws 64 sets of weights from a Dirichlet distribution with four unit parameters and seed 134. It calculates each design’s eight-event median under each set, then compares its rank with the equal-weight ranking. The lowest tenth contains 32 of 313 residential designs or seven of 68 commercial designs. Axis ranges differ between panels.

* **Outage weather (Section 3.5).** `outage_temperatures.csv` contains the hourly dry-bulb inputs for the two outages in the paired tenement comparison. Select `temperature_c` from the corrected weather series at the 24 hourly timestamps starting at each Table S1 interruption, including the start and excluding restoration. The starts are 22 August 2017 at 13:00 and 26 July 2023 at 15:00 (Hong Kong time). The outdoor mean uses all 24 hours. The indoor median uses each design's occupied degree-hours above 32 °C divided by its occupied hours.
* **Fig. 7 and Table S8b.** Panels a and b use all complete designs in 2022. Panel c uses the same complete designs across the eight heatwaves. Panel d follows the 14 residential designs in every lowest decile. Rows are sorted by floor position, operating design and household group. For each event, the mean absolute difference compares BERI in that event with the median of the other seven. The two median stage scores refer to the 14 designs only.
* **Cooling at 70% capacity.** Join `cooling_load_hours.csv` to `design_stages.csv` by event, prototype, floor, operating design and household group. The column `hours_at_limit` counts requested hours at or above 70% of rated output during normal operation, weighted by conditioned zone area. Divide this value and the additional degree-hours `dB` by the corresponding requested hours `H`. The paired cooling sample contains 323 residential and 170 commercial designs with eight events each. Each design receives equal weight.
* **Demand and timing.** In `event_demand.csv`, the default values use rated capacity. Limited values use 70% capacity. Peaks are 15 min means except for `hourly_peak_MW`. The education comparison removes educational buildings before finding the maximum. For events with a Sunday peak at 13:45 Hong Kong time, `education_change_pct` gives the change in mean educational demand between the hours beginning at 13:00 and 14:00. Other events have no entry for this comparison.
* **Storage experiment.** Each row of `storage_pairs.csv` compares the thicker internal layer with the reference in one dwelling type and heatwave. The differences in degree-hours (`delta_Kh`) and duration (`delta_h`) refer to the hottest occupied room at each interval. The change in additional cooling deficit is `delta_S - delta_S0`, where the two terms are the changes in degree-hours after restoration and under uninterrupted operation over the same hours.

## Residential electricity checks (Tables S14–S15 and Fig. S25)

    python -B revision/utility_comparison.py
    python -B revision/housing_peaks.py --meter-archive path/to/All_Data.zip
    python -B revision/Source_data/Plotting_code/S25.py

Table S14 compares each period's share of annual residential sales with household-weighted simulations in approximate supply areas. CLP Power quarterly sales are differences of cumulative disclosures. HK Electric first-half shares use district totals. Coverage varies by area.

For Table S15, supply the original HKUST electricity dataset (Li et al., Scientific Data 11, 1284, 2024) as All_Data.zip. Install the packages in requirements.txt, including openpyxl. The script fits a separate multiplier to each feeder on matched hours from 1 May to 25 June 2023 and tests it from 10 July to 6 August. Daily peak error compares magnitudes independently of timing. Timing uses a circular clock and reports both any tied maximum and the first maximum. The multiplier applies only to feeder loads.

The heatwave profiles use 96 private high-rise designs and contemporaneous meter readings, each normalised by its event mean. The July 2023 window overlaps the test period. The figure can be drawn directly from the published mean profiles. Use --help on the two comparison scripts for options to rebuild the model series from local inputs.

## Residential indoor heat exposure (Table S13)

    python -B revision/residential_exposure.py

The script recomputes the full-sample and higher-support results for Hong Kong, Ho Man Tin, Mong Kok and Tsim Sha Tsui and compares them with the distributed table. The 2009, 2014, 2018 and 2022 events each have 480 complete residential outage trajectories.

The [data directory](Source_data/Figure_source_data/) includes the following files.

| File | Contents |
|---|---|
| `room_occupancy.npz` | One array per year, ordered by residential design in the stage table, then by 96 quarter-hours, room (living room, bedroom) and variable (air temperature in °C, simulated occupants). |
| `resident_weights.csv` | Allocated population by dwelling type and floor position for each study area and sample. |
| `residential_exposure.csv` | Mean exposure (K·h per resident) and total burden (person·K·h). The `resident_` columns use room occupancy. The `area_` columns use room-area weights. The `high` flag selects the subset with stronger building inventory evidence. |

At each 15-minute interval, multiply the temperature excess above 32 °C in each room by its simulated occupants and 0.25 h. Sum over rooms and the 24-hour outage to obtain the household burden. All trajectories include an interval with the full household present, so the maximum combined room count gives the household size. Within each dwelling type and floor position, divide the sum of household burdens weighted by represented households by the corresponding number of residents. Multiply the resulting exposure by the allocated population of each group and sum to obtain regional burden. Dividing by the regional population gives mean exposure.

For the area-weighted comparison, the occupied living room and bedroom contribute 44/82 and 38/82 of their degree-hours, respectively. Average these values using household weights within each group and apply the same spatial population allocation. Building DH32 and BERI retain their area-based room weights throughout.

## Building design scores

Source_data/Figure_source_data/design_stages.csv contains 650 designs across eight events. R denotes residential designs and B commercial designs. The design key is pid, floor, slot and arm. Area and household weights are separate. B and B+dB are rated and reduced-capacity thermal deficits over requested hours H. DH32 and S are outage and restoration deficits over Hocc and hR respectively. Each stage uses 1/(1+D/1 K) with D in kelvin. A complete four_local score averages N, C, O and R. Missing scores remain missing.

scores.csv.gz in the same folder contains only use class, five model scores, DH32 and occupied outage hours for 215,611 eligible 2022 components, sorted without identifiers, geometry or population. The public calculations use these de-identified scores. The earlier stages207.csv is retained for comparison with the original solver replay only.

For detailed tables install SciPy and run the following from the repository root. Scripts write derived tables next to the scripts.

    python -B revision/Research_analysis/BERI218/audit.py
    python -B revision/Research_analysis/BERI218/same_stage.py
    python -B revision/Research_analysis/BERI218/shortlist_sensitivity.py
    python -B revision/Research_analysis/Screening217/check.py
    python -B revision/Research_analysis/Screening217/verify.py

This release reproduces downstream analyses from simulation aggregates. Full solver replay, geographical joins, meter comparisons and document assembly require local archives.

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

## 核验完整本地数据

从代码目录执行。完整核验需要保留两个项目文件夹原名和本地未纳入 Git 的内容，另带上整个 HK-Heatwave-Backup。可将备份放在代码目录的同级，放在其他位置时在命令末尾添加 `--backup "实际备份目录"`。选用较短的 Windows 本地路径，启用长路径支持，保留原始数据、归档及其相对目录。仅运行可信项目副本中的脚本。

在 Windows x64 上使用两个 Python 环境。地理环境用根目录的 environment.lock.yml 创建。主环境使用 Python 3.13 和 revision/requirements.txt。图 1 依赖桌面版 PowerPoint，所有图片使用 Times New Roman。以下命令在已激活主环境的 PowerShell 中运行。

    conda env create -f environment.lock.yml
    python -m pip install -r revision/requirements.txt
    $geo = conda run -n hk-heatwave-repro python -c "import sys; print(sys.executable)"
    $geo = ($geo | Where-Object { $_.Trim() } | Select-Object -Last 1).Trim()
    python -B revision/verify_chain.py --geo-python $geo

核验按以下顺序执行，出错即停，不调用 EnergyPlus。各阶段可以独立运行。单独运行时，如备份放在其他位置，先设置环境变量 HK_HEATWAVE_BACKUP。地理环境用于输入准备、空间映射和部分绘图。检查使用临时目录或内存，保留原始求解和定稿文件。

| 入口 | 核验范围 |
|---|---|
| src/check_inputs.py --full-local | 检查归档文件、清单和文件摘要。 |
| stock_check.py | 从建筑和人口数据重建存量、人口、原型及两张模型输入表。将新生成的建筑和模型表传给 upstream_check.py。 |
| upstream_check.py | 从 NASA 小时缓存、HKO 日值、PolyU 气象缓存及 WRF 网格重建八场小时气象、全年 8,760 小时和建筑网格及构件映射。检查 19 个来源位置、21 个直接输入摘要，重建 13 张准备表、5 张存量表、17 个 EPW 和事件日程。 |
| spatial_inputs.py | 从 HKBFETD v2、几何及用途证据重建用途分类、分层面积、样本范围和 217,308 个构件的足迹及空间关联。 |
| replay.py verify | 检查引擎及模拟输入，包括各轮反馈。 |
| regenerate.py | 根据模型与行为参数重建基础输入，核对 IDF、年度日程、天气和引擎。 |
| continue_feedback.py verify、check_restart.py | 从原 SQL 复算五区逐轮热量、日与子步误差、回热日程及停止条件。 |
| results_check.py | 核验 120 份年度序列。pair_inputs.py 从已验收轨迹重算住宅和商业配对表，接入商业反馈和全部 5,200 行分项、缺评与 BERI。 |
| map_check.py、reproduce.py | 逐场比对八张构件评分表，复核八场中位数和评分统计。 |
| figures_check.py --geo-python 路径 | 在临时副本从绘图数据和 Fig1.pptx 导出正文 9 图、补充材料 25 图。比对 PNG 的 RGB 像素和 PDF 文件名集合。 |
| residential_exposure.py | 利用客厅和卧室的温度与在场人数核对四场热浪的住宅人口热暴露。 |

### 复现边界

复算采用相同的热浪事件、行为参数、建筑用途、设备信息和样本纳入标准。各阶段在临时目录重建表并与归档比对。生成模拟输入时使用已核对的存量与气象归档。无求解核验用已保存的时间序列、反馈 SQL 和收据，从配对到评分、空间汇总和绘图传递重建结果。辅助绘图数据、实测对照、地图底图和框架图仍需随项目迁移。PDF 只比对文件名集合，跨机字体、Office 与渲染库可能引起像素差异。

如需保存重建的配对表、年度表、反馈表、评分和地图，使用下列命令，指定尚不存在的目录。实际求解及自动接续见 [REPLAY.md](REPLAY.md)。

    python -B revision/results_check.py --output ../rebuilt_tables
    python -B revision/figures_check.py --geo-python $geo

全图核验使用随本地项目迁移的正式映射归档。旧求解归档可单独核验。仅当重建的设计分项与正式数据一致时，才能在绘图命令后加 --results 指定重建目录。

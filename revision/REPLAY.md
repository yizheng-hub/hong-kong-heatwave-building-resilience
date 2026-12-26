# 迁移与 EnergyPlus 复算

从代码目录运行。使用 Windows x64、Python 3.11 或以上、PyArrow 和原版 EnergyPlus 26.1.0（6f2e40d102）。保留 software/energyplus、local_workspace 和 revision。把 HK-Heatwave-Backup 放到代码目录的同级，或用 --backup 指定新位置。也可设置 HK_HEATWAVE_BACKUP。支持 --workspace 和 --engine 指定其他位置。推荐本地短路径。Git 只分发入口和校验依据，原始输入包随本地项目备份迁移。

### 只读检查

    python -B revision/replay.py verify
    python -B revision/replay.py list --group annual
    python -B revision/reproduce.py

第一条核对引擎的 59 个文件、完整实验键集合、压缩件及解压后的 IDF、日程、气象文件，重算每个输入指纹。第二条打印分组和求解键。第三条独立复算已归档的 BERI 统计。以上均不启动求解。索引依赖完整备份，即使只选单项也检查全体键。可通过 --backup "../HK-Heatwave-Backup" 改用另一份备份。

| 分组 | 输入数 | 内容 |
|---|---:|---|
| annual | 120 | 住宅年度 |
| prior | 254 | 已复用的历史事件输入 |
| housing | 10943 | 住宅热浪 |
| commercial | 3524 | 商业热浪 |
| supplement | 16 | 0085、0090、0068 唐楼高温复核后的降容和停电补算 |
| pilot | 10 | 单例反馈先导迭代 |
| feedback | 799 | 74 组反馈实验的各轮输入 |

### 在新目录重建输入

    python -B revision/replay.py prepare --key KEY --output ../prepared

将 KEY 替换为 list 返回的完整 64 位键。prepare 只解出 in.idf、schedules.csv 和 w.epw。手工检查后如需实际计算，用 run 代替 prepare，指定另一个全新输出目录。整组可用 --group annual --batch 代替 --key KEY。按键串行执行，输出目录下每键一个子目录，已有目录拒绝覆盖。批量运行前按各组实际 SQL 输出预留容量，余量低于 10 GiB 时停止派发。在输出目录创建 STOP.json 会在下一次派发前停止。请在独立位置运行，保留原始备份。

每次 run 从冻结的物理输入重新启动 EnergyPlus。反馈各轮使用当时的日程，按键独立计算。这里不重新拟合参数、不重新计算反馈迭代路径，也不把历史隔离样本转为合格。求解成功后仍需核对 SQL、物理判据和配对。原始数据清洗、早期探索性分支和原稿试跑不属于此清单。原稿工作流见项目根目录 README。复算统计默认读取定稿数据，不自动替换为新输出。

### 从模型生成输入并接续反馈

先按 [README.md](README.md) 完成无求解核验，保持相同环境。以下入口用 HK_HEATWAVE_BACKUP 定位备份。不要使用 Python 优化模式。仅在确实要启动求解时运行带 run 的命令。指定项目和备份外的独立本地目录（示例 ../new_run 与代码目录同级），一次只开一个进程。保存所有轮次的完整 SQL，容量按未压缩输出另计。

    python -B revision/continue_feedback.py verify
    python -B revision/check_restart.py

上两条只读归档或在临时副本测试接续。下两条 run 按需二选一。第一条只跑办公先导和 74 组商业反馈，可用 --case 指定登记名称。第二条从 14,857 组基础输入开始，覆盖反馈和汇总。两者共用同一输出布局。将 ../new_run 改为实际存储位置。

    python -B revision/continue_feedback.py run --output ../new_run
    python -B revision/fresh_results.py run --output ../new_run
    python -B revision/fresh_results.py check --output ../new_run

重复原命令会校验并复用已完成键。每轮在临时目录写入，成功后按键归档。STOP.json 或剩余空间低于 10 GiB 时停止新派发。check 要求已有完整输出，不启动求解。全量入口从新 SQL 提取逐刻钟数据，核对原序列后生成 verified_ 开头的结果目录，可作为 figures_check.py 的 --results 参数。

每轮用上轮 SQL 重算五区回热，复核日误差、子步误差、未饱和回热、投影、停滞及原始停止判据。定稿复算保留 63 组通过和 11 组隔离。迭代日程若仅有序列化尾差，先按相对及绝对容差 1e-7 比对，再用归档精度恢复并核对完整键。输入键、告警、物理判据或结果偏离定稿时停查。新入口仅复现登记实验，仍需要归档作为核验依据。

### 历史控制器

旧控制器保留原签名检查、批次状态、物理门和双卷约束。新入口使用全新工作目录，不读取旧锁或执行旧清理。旧卷名仅用于识别历史收据。只有在独立副本上研究旧控制器时才需要另设 HK_HEATWAVE_SCRATCH，指向备份盘上的独立空目录，并用 python -B revision/workspace_paths.py --register 在新设备登记健康卷。登记文件 local_workspace/machine_volumes.json 为本机专用，不随项目迁移。卷变更、缺盘或已有登记时拒绝重新登记。旧脚本的签名仍绑定当时版本，原件见 revision/Archive/legacy_solver_sources.zip。新机器使用 replay.py 回放冻结输入或使用 fresh_results.py 重建并接续，无需登记磁盘或重启旧任务。

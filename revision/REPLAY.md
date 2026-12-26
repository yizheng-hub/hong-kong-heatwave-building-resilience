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
| pilot | 10 | 单例反馈先导迭代 |
| feedback | 799 | 74 组反馈实验的各轮输入 |

### 在新目录重建输入

    python -B revision/replay.py prepare --key KEY --output ../prepared

将 KEY 替换为 list 返回的完整 64 位键。prepare 只解出 in.idf、schedules.csv 和 w.epw。手工检查后如需实际计算，用 run 代替 prepare，指定另一个全新输出目录。整组可用 --group annual --batch 代替 --key KEY。按键串行执行，输出目录下每键一个子目录，已有目录拒绝覆盖。批量运行前按各组实际 SQL 输出预留容量，余量低于 10 GiB 时停止派发。在输出目录创建 STOP.json 会在下一次派发前停止。请在独立位置运行，保留原始备份。

每次 run 从冻结的物理输入重新启动 EnergyPlus。反馈各轮使用当时的日程，按键独立计算。这里不重新拟合参数、不重新计算反馈迭代路径，也不把历史隔离样本转为合格。求解成功后仍需核对 SQL、物理判据和配对。原始数据清洗、早期探索性分支和原稿试跑不属于此清单。原稿工作流见项目根目录 README。复算统计默认读取定稿数据，不自动替换为新输出。

### 历史控制器

旧控制器保留原签名检查、批次状态、物理门和双卷约束。新入口使用全新工作目录，不读取旧锁或执行旧清理。旧卷名仅用于识别历史收据。只有在独立副本上研究旧控制器时才需要另设 HK_HEATWAVE_SCRATCH，指向备份盘上的独立空目录，并用 python -B revision/workspace_paths.py --register 在新设备登记健康卷。登记文件 local_workspace/machine_volumes.json 为本机专用，不随项目迁移。卷变更、缺盘或已有登记时拒绝重新登记。旧脚本的签名仍绑定当时版本，原件见 revision/Archive/legacy_solver_sources.zip。新机器复算使用 replay.py 即可，无需登记磁盘或重启旧任务。

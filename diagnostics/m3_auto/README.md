# M3 双分支自动搜索

默认只用 **seed 42**，完成三轮后直接出榜。固定 M1 的配对损失、M2 的组批方法、PG 和停止损失。只比较 M3 中未配对内容监督的更新规则、负样本数以及固定权重对照。Dolly、Math 分别训练，同一个候选在两域和各个 n 上使用相同的 M3 配置。

## 运行

在已有 EasyGAD 的 Linux 环境中，从仓库根目录操作。单卡可完成全部流程。两张卡使用两个终端，共享同一个工作目录和 run ID。

```bash
cd ~/EasyGAD
git pull --ff-only
bash diagnostics/m3_auto/run.sh 2 --check
bash diagnostics/m3_auto/run.sh 2
```

第二张卡可随时加入。

```bash
cd ~/EasyGAD
bash diagnostics/m3_auto/run.sh 1
```

查看结果。

```bash
cat diagnostics/results/m3_auto/v1/M3_LEADERBOARD.md
cat diagnostics/results/m3_auto/v1/champion.json
```

- `--dry-run` 只列候选、历史对照和预算，无需 GPU、模型或训练数据。也可在本地运行 `python -B -m diagnostics.m3_auto.search --dry-run`。
- `--check` 检查选定轮次需要的模型文件、依赖包、数据列、评测样本数和显卡容量。不会加载大模型或启动训练。正式运行时会自动执行这些检查。
- 想先看首轮就加 `--until 1`。之后去掉参数重跑同一命令，会从已完成的位置继续。相同 run ID 可向后扩展轮次。
- 默认 `--run-id v1 --finalists 2 --until 3`，所有 n 只跑 seed 42。未显式传入 `--seeds` 时，即使旧命令带有 `--until 4` 也只跑到 R3。所有 worker 保持相同设置。
- 从旧四轮计划续跑时，请先结束旧版搜索进程。更新代码不会改变已经启动的 Python 进程。使用原 run ID 和原有其他设置启动新版即可。程序会校验训练、数据和评分配置，复用 seed 42 的已完成任务，旧的额外种子记录保留在磁盘但不参与排名。原来的冠军记录另存到 `rounds/previous_champion.json`。
- `--fresh-controls` 禁用历史 PNCE 结果复用。PG-only 是历史参照，始终不参加晋级。
- `--squad` 在锁定最佳过线方法后，补评其 seed 42 的 Dolly n=1、2、3 全量 SQuAD。可在搜索结束后追加此选项。依赖本地 SQuAD 数据和对应模型目录，包括复用的旧模型。它不改变排名。MT-Bench 和 Win vs. Clean 没有加入本轮搜索。

## 搜索过程

| 轮次 | 动作 | 默认最多新增的单数据集训练数 |
|---|---|---:|
| R1 | n=1，seed 42，9 个候选，其中 2 个复用历史结果 | 14 |
| R2 | 从过线者中挑两个父配置分别试 U 的 K=16，有自动方法过线时保留至少一个自动父配置。对最佳固定权重与下一档较小值取中点，0.15 下一档为 0 | 6 |
| R3 | 前两轮合并排名，取过线的前两名补测 n=2、3，并连同原 n=1 一起比较 | 8 |

默认最多 28 次单数据集训练，不含失败重试。每个 0.5B 检查点保存 BF16 权重，默认整轮建议预留约 35 GiB 磁盘空间并留意评测缓存。梯度方法有额外反传成本，无法从表中训练数直接推算总时长。

R1 读取已提交的 `m3u_pnce_base_sweep` 中 `pb_B_w03` 和 `pb_B_w05` 的完整 n=1 结果。它们对应原手工命令，缺少训练摘要的项不补造梯度数据。若 B 0.3 晋级，Dolly n=2、3 还会核对 `checkpoints/m3u_final/pb_B_w03_dolly_n*/train_summary.json` 与 `m3u_final_pb_B_w03` 记录。未通过核对时训练新模型。

## 每一步如何更新

M 支使用 canonical 去重、5 轮 Sinkhorn 和 ht_clipped。U 支使用静态 pnce_base、unmatched_only，首轮每个位置有放回抽取 8 个负样本。U 已按全批合格内容位置数归一化，不再乘一次覆盖率。M1 的配对数与 U 的负样本数独立。

记 gM 和 gU 为两个内容损失对共享模型参数的梯度，c 为二者余弦，a = min(1, ‖gM‖ / ‖gU‖)。所有方法每个逻辑批次只加一次停止损失、合并后只裁剪一次、AdamW 更新一次。

| 策略 | R1 更新规则 |
|---|---|
| fixed | 原有 M + wU，w 取 0.15、0.3、0.5 |
| cosine | U 系数为 max(0,c)，不再乘 0.3 |
| norm_cosine | U 系数为 a × max(0,c) |
| cov | 去掉 M 等目标常数和 U 覆盖率对统计值的影响。用当前均值损失相对历史均值的比率计算全历史变异系数。M 系数为 1，U 系数为 CoV_U / (CoV_M + CoV_U)，两者都为零时取 0.5 |
| pcgrad | gM 保持原样，冲突时从 gU 移去平行于 gM 的分量，再乘 0.3 |
| pcgrad_norm | 同样的单向投影，改乘 a，限幅依据投影前范数 |
| alternate | 完整批次轮流更新 2M 和 2 × 0.3U，保持总步数。每步都做组批和配对 |

梯度类策略对整批 M、U 和停止项分别反传，使用共享参数的梯度，不在互斥的 token logits 上计算夹角。每一步权重都停止求导。无有效 M 时新策略只更新停止项，无 U 时回退到 M 和停止项。梯度法还处理零范数。固定加权保留原训练路径。CoV 和单向投影为针对本任务的变体。

查看榜单的 U 启用步占比、实际系数、相对梯度范数和裁剪率。内容覆盖率按系数非零的位置计数，无法证明每个位置都有非零梯度。各任务的 `train_summary.json` 还记录 `unm_balance.capped_steps` 等统计。

## 如何读排名

1. 沿用旧版检测门槛，每个种子、每个 n 单独判断。两个域的 Full 和 Sander 都要求 |z| ≤ 1.65，Dolly 的 OW train z ≤ 2.5，Math 的 OW train z ≤ 4.5 且 OW orig TPR@5% ≤ 10%。Dolly n=1 的 OW orig 窗口口径与旧表有差异，仅展示。Math n=3 的 M1+M2 自身 TPR 约为 11.29%，仍保留 10% 门槛。
2. 按 Table 23、16 中对应 n 的 M1+M2 作为 0 分，按表格精度和 `scoring.py` 中的固定尺度计算有方向的变化。Dolly 四票分别为两列 NLL 的平均、Rep、ROUGE-L、5-Task。LAMBADA 已包含在 5-Task 中。Math 七票为两列 Chat、三列 Completion 的 numeric accuracy、NLL、Rep。strict accuracy 另存供检查。
3. 默认等权平均 n=1、2、3 的 seed 42 结果。过线者按两个域中较低的分数排序，同分看两域均值。逐列变化和门槛失败原因保存在 `history.json`。以上尺度属于选模规则，自动权重只作用于训练。
4. 默认 R3 完成即生成 `champion.json`，单种子标准差为 null。`dual_gain` 表示两域汇总分都高于 M1+M2，`best_tradeoff_only` 只给出最佳过线者、冠军留空，`no_eligible_method` 表示没有最终过线方法。不从失败候选中强行选冠军。

本流程沿用已经参与过选模的基准测试集，适合探索。新增训练种子衡量训练波动，不能替代独立评测集。双域综合提升也不能证明每一列都优于 Clean-SFT。冻结方法后，应单独验证并披露选模过程。

## 显存与中断

每个 worker 仅使用指定的一张物理卡。默认训练启动需要 20 GiB 可用显存。vLLM 在 80 GiB 卡上使用 0.20，在 40 GiB 卡上使用 0.35，启动门槛至少为 16 GiB。任务切换时辅助进程短暂保留最多 12 GiB，留出至少 2 GiB 余量，并在模型使用 CUDA 前握手释放。过期、等待其他 worker、OOM 等待和退出时释放。显存刚好时优先启动模型。没有独占锁能限制其他用户，脚本也不会操作其他用户的进程。

- `M3_HOLD_GB=0` 关闭短时保留，不关闭显存检测和重试。默认值 12，允许 0 到 24 GiB。请遵循共享机器的调度规则。
- `M3_HOLD_SEC` 默认 30 秒，上限 120 秒。`M3_GPU_POLL_SEC` 默认 30 秒，`M3_GPU_WAIT_SEC` 默认 90 秒，`M3_GPU_RETRIES` 默认 60。
- 单阶段累计等待 300 秒即归还任务，其他卡可以接手。同一 worker 对同一任务最多经历 6 次等待超时。显存不足之外的错误保留日志，其他任务仍会执行。缺少结果时停在当前轮，修复后重跑相同命令即可。
- `checkpoints/m3_auto/<run-id>/` 保存模型，`diagnostics/results/m3_auto/<run-id>/` 保存榜单、轮次和任务记录。`logs/` 与 `errors/` 记录子进程输出及异常。`raw/` 记录原始评测。进程退出时系统自动释放任务文件锁。断点粒度是训练、检测、Completion 与 Chat 各阶段，训练中途退出会从该模型的第一个训练步重来。

## 本地测试

```bash
python -B -m unittest discover -s diagnostics/m3_auto -v
python -B warmup_debias/11_matched_distillation/test_m3_balance.py
```

测试使用 CPU 小模型、真实历史指标和模拟的显存接口。它们覆盖跨微批梯度、计分、任务并行、交接、异常与续跑，不验证实际 CUDA 显存峰值或下游分数。

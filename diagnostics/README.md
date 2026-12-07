# `diagnostics/` — 改写后残余水印信号的机制诊断实验套件

> **适用范围**：仅限 `Qwen2.5-0.5B` 学生模型、KGW `simple_1`（$\gamma=0.5, \delta=3.0, k^\star=15485863$）蒸馏实验。  
> **隔离保护**：本套件只读复用 `wm_basin/`、`baseline_acl/`、`warmup_debias/`、`wm_test/`，**绝不修改** `wm_basin/results/`、`baselines/results/` 或 `wm_basin_work/suspects_mw100/` 中的任何已有结果；所有新产出均写入 `diagnostics/results/` 与 `wm_basin_work/suspects_mw100_diag/`。

## 推荐执行顺序（0 → H3 → H1 → H2）

| 阶段 | 目录 | 核心目的 | 一键运行命令（服务器 `~/EasyGAD`） |
|---|---|---|---|
| **实验 0** | `exp0_protocol_baseline/` | 复用已完成的 `Clean-Warmup` 读数；刷新符号 Bug 修复后的 2 个 WN Open-Weight（~1 min）；输出同源起点位移表与总表 | `CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp0_protocol_baseline/run.sh` |
| **实验 H3** | `exp1_h3_clean_paraphrase/` | 无水印教师数据经相同 DIPPER (`Clean-UP`) 与完整对称 TP 方案 A (`Clean-TP`) 改写，单种子 `seed=42`（可通过 `SEEDS="42 43 44"` 扩展）同栈 fp32 SFT 蒸馏与对比 | `CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp1_h3_clean_paraphrase/run.sh` |
| **实验 H1** | `exp2_h1_ngram_retention/` | 统计 $n=1,2,3$ 的 `(prev n-gram, token)` 保留率、真密钥绿表保留对 vs 改写对命中率拆解、梯度沿 $\hat{\Delta}_{\text{wm}}$ 投影及高/中/低三分层单种子 `seed=42` 蒸馏 | `CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp2_h1_ngram_retention/run.sh` |
| **实验 H2** | `exp3_h2_local_destruction/` | 在 UP(DIPPER) 上做词序打乱 / 同义词替换 / 英-中-英回译压低保留率近 0，单种子 `seed=42` 蒸馏并与 H3 `Clean-UP` 对比三类检测器 + 能力指标（含可选辅助 GSM8K） | `CUDA_VISIBLE_DEVICES=0 bash diagnostics/exp3_h2_local_destruction/run.sh` |

## 统一实验协议（写入每次运行的 `run_config.json` 与汇总表头）

- **统一盆地扫描半径**：`R_2D = ±8.422735`、`R_1D = ±11.230313`（`29×29 / 81`, `--own-axis --invert-z`），与 Batch 1 及 `basin_plots_unified_r842` 完全一致。
- **同源参照点**：SFT 阶段模型位移严格相对同源 SFT 起点（`verl_sft` 用 `kgw_delta3_warmup`，`fp32_sft` 用 `wd_d3f_01_vanilla`，`task_ctrl` 为 `clean_warmup_control`），绝不混用 `kgw_delta3_gad` 轴。
- **多检测器最坏情况列**：所有汇总表自动附带 `Worst Unseen -log10p`（取 WM-Basin、Sander'24、OW-orig 最大值）与 `Worst All -log10p`（含 OW-train 上界），并标注触发检测器。
- **固定 `lm_eval` 口径**：`arc_easy,hellaswag,piqa,boolq,lambada_openai`，统一 `--num_fewshot 0 --batch_size 16 --seed 42`；仅实验 H2 默认开启 `--include-gsm8k` 作为辅助参考并明确标注"0.5B 下噪声大，仅作辅助"。
- **密钥隔离原则**：评估模块与 H1 绿表拆解可使用真密钥 $k^\star$；所有改写、分层、局部破坏脚本均严禁接触 $k^\star$。

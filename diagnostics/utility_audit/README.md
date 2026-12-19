# `diagnostics/utility_audit/` — 隔离式效用与下游能力评测套件

本套件用于在不触动 **50 模型主表**（`diagnostics/results/multi_model_50/`）、`wm_basin_work/`、`unified_sft/` 或任何现有权重的前提下，对核心单模型补齐以下效用与下游指标，并自动计算相对 `Base → Clean SFT` 的 **蒸馏收益保留率（Retention %）**：

1. **`nll`**：分层 Clean NLL / Q1 NLL / EOS 校准（含 `base_qwen25_05b` 锚点，约 2–3 分钟）。
2. **`dolly_ppl`**：复用已有 Dolly-500 JSONL（缺失时自动生成），统一评分 ROUGE-L（14B 教师 & 人工）、Seq-Rep-3、严重重复率及 **Llama-3-8B PPL**。
3. **`lmeval_fast`**：`arc_challenge`、`truthfulqa_mc2`、`mmlu`（0-shot, seed=42）。
4. **`mt_bench`**：MT-Bench 80 题 × 2 轮（本地 `Qwen3-32B` 裁判）。
5. **`soft_win_rate`**：Dolly-500 对称双顺序盲评 Soft Win Rate，固定参照为 **`sft_u_clean_s42`**（独立缓存与历史文件，不污染旧 Clean-GAD 历史）。
6. **`squad`**：SQuAD 1.1 0-shot EM / F1（放最后跑）。
7. **`gsm8k`**：GSM8K（默认 0-shot，可用 `GSM8K_FEWSHOT=5` 切换，放最后跑）。
8. **`summary`**：汇总生成 `diagnostics/results/utility_audit/UTILITY_AUDIT_SUMMARY.md` 与 `utility_audit_summary.json`。

## 默认 8 个核心模型

- `base_qwen25_05b`（下界锚点）
- `sft_u_clean_s42`（上界锚点 + Soft Win Rate 固定参照）
- `sft_u_vanilla_s42`（$n=1$ Vanilla SFT）
- `wd_11_matched_b8_k1_s42`（$n=1$ M1, 46.8% 覆盖）
- `n2_matched_p2_b16_p1024_s42`（$n=2$, 20.1% 覆盖）
- `n3_matched_p3_b16_p2048_s42`（$n=3$, 7.57% 覆盖）
- `sft_u_tp_s42`（TP）
- `sft_u_up_dipper_s42`（UP-DIPPER）

如需扩展到其余统一 SFT 基线，只需覆盖 `MODELS="..."` 环境变量即可。

## 服务器分步运行命令（`~/EasyGAD`）

```bash
# 第一步（最快，约 15-25 分钟，单卡）：先看 Base 锚点 + NLL + Dolly/PPL + ARC-C/TruthfulQA/MMLU
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  STAGES="nll dolly_ppl lmeval_fast summary" \
  bash diagnostics/utility_audit/run_utility_audit.sh 0

# 第二步（32B 裁判，核心指令遵循指标）：MT-Bench + Soft Win Rate vs sft_u_clean_s42
# 若 80GB 单卡直接 JUDGE_GPUS="0"；若 40GB 双卡设 JUDGE_GPUS="0,1"
JUDGE_GPUS="0,1" STAGES="mt_bench soft_win_rate summary" \
  bash diagnostics/utility_audit/run_utility_audit.sh 0

# 第三步（放最后跑的生成式下游）：SQuAD 1.1 + GSM8K
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  STAGES="squad gsm8k summary" \
  bash diagnostics/utility_audit/run_utility_audit.sh 0
```

> 若服务器离线且尚未下载 MT-Bench / SQuAD 官方题目，需先在有网环境执行一次 `python down/MT-Bench/run_mt_bench.py --prepare-data` 与 `python down/SQuAD/run_squad.py --prepare-data`（或把 `down/*/data` 同步到服务器）。

# Experiment H1: Stratified Distillation by Local (prev n-gram, token) Retention

- **Generated (UTC)**: `2026-12-07T13:30:40.016270+00:00`
- **Scope**: `Qwen2.5-0.5B` student, KGW `simple_1` ($\gamma=0.5, \delta=3.0$, $k^\star=15485863$)
- **Retention & Greenlist Breakdown**: see `diagnostics/results/exp_h1/retention_report.md`.
- **Gradient Projection Diagnostic**: see `diagnostics/results/exp_h1/grad_projection_diag.md`.
- **Seeds**: `42` | **Epochs per tertile**: `1` (equal sample count across all strata).
- **Unified Basin Scan Radii**: `R_2D=8.422735, R_1D=11.230313`
- **Homologous Reference Origin(s)**: `ref=wd_d3f_01_vanilla, task_ctrl=clean_warmup_control`
- **Pinned `lm_eval` Protocol**: `tasks=arc_easy,hellaswag,piqa,boolq,lambada_openai, fewshot=0, bsz=8, seed=42`

## 1. 三类检测器与多检测器最坏情况汇总（按组 `mean ± std`）

| Group | Seeds | WM TPR@1/5/10% | WM AUROC | WM Rank/200 (`p_rank`) | WM Pooled $z$ | Sander TPR@5/1/0.1% | Sander $z$ (`-log10p`) | OW-orig TPR@5% (`-log10p`) | OW-train TPR@5% (`-log10p`) | **Worst Unseen `-log10p`** | **Worst All `-log10p`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref:base_qwen25_05b` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.677` | `159.0` (`0.795`) | `-0.80` | `2.0%` / `0.0%` / `0.0%` | `+0.29` (`0.42`) | `1.6%` (`0.57`) | `3.0%` (`2.31`) | `0.57` [OW-orig] | `2.31` [OW-train] |
| `ref:clean_gad_control` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.323` | `177.0` (`0.885`) | `-1.19` | `2.0%` / `1.0%` / `0.0%` | `+0.89` (`0.73`) | `0.0%` (`0.39`) | `2.0%` (`0.89`) | `0.73` [Sander24] | `0.89` [OW-train] |
| `h1_up_low` | 1 | `0.0%` / `0.0%` / `17.0%` | `1.000` | `23.0` (`0.115`) | `+1.12` | `1.0%` / `1.0%` / `0.0%` | `-0.69` (`0.12`) | `4.8%` (`1.52`) | `4.0%` (`2.65`) | `1.52` [OW-orig] | `2.65` [OW-train] |
| `h1_up_mid` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.999` | `29.0` (`0.145`) | `+0.98` | `1.0%` / `1.0%` / `0.0%` | `+0.39` (`0.46`) | `4.8%` (`1.07`) | `6.0%` (`3.03`) | `1.07` [OW-orig] | `3.03` [OW-train] |
| `h1_up_high` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.994` | `42.0` (`0.210`) | `+0.82` | `3.0%` / `0.0%` / `0.0%` | `+1.35` (`1.05`) | `4.8%` (`0.98`) | `4.0%` (`2.46`) | `1.05` [Sander24] | `2.46` [OW-train] |

## 2. 生成质量与通用能力指标（Dolly-500 + `lm_eval`）

| Group | Seeds | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | Seq-Rep-3 ↓ | Severe-Rep % ↓ | PPL (Llama-3-8B) ↓ | Avg4 (ARC/HS/PIQA/BoolQ) ↑ | LAMBADA Acc ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref:base_qwen25_05b` | 1 | — | — | — | — | — | `60.62` | `51.91` |
| `ref:clean_gad_control` | 1 | — | — | — | — | — | `61.20` | `53.93` |
| `h1_up_low` | 1 | `0.2218` | `0.1969` | `0.2245` | `23.60%` | — | `62.07` | `45.08` |
| `h1_up_mid` | 1 | `0.2370` | `0.1840` | `0.2359` | `26.40%` | — | `61.60` | `48.40` |
| `h1_up_high` | 1 | `0.2660` | `0.2236` | `0.1391` | `12.60%` | — | `61.50` | `49.18` |

## 3. 参数空间几何与同源起点位移（统一扫描半径 + 显式参照点）

| Model / Group | Ref Origin (`ref_origin`) | Task Ctrl | Scan Radii (`R_2D / R_1D`) | Center `-log10p` (`z`) | Max 2D `-log10p` | Total `||Δ||_2` | Along $w$ | Escape % |
|---|---|---|---|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | `—` | `—` | `8.42 / 11.23` | `0.57` (`+0.61`) | `3.21` | — | — | — |
| `clean_gad_control` | `—` | `—` | `8.42 / 11.23` | `0.61` (`+0.69`) | `2.45` | — | — | — |
| `h1_up_high_s42` | `wd_d3f_01_vanilla` | `clean_warmup_control` | — | — | — | `1.2002` | `-0.9770` | `+89.6%` |
| `h1_up_low_s42` | `wd_d3f_01_vanilla` | `clean_warmup_control` | — | — | — | `1.2628` | `-0.9979` | `+91.5%` |
| `h1_up_mid_s42` | `wd_d3f_01_vanilla` | `clean_warmup_control` | — | — | — | `1.2239` | `-0.9768` | `+89.6%` |

## 4. 逐模型 / 逐种子明细

| Model (`model_name`) | Group | Seed | WM TPR@5% | WM AUROC | WM Rank (`p_rank`) | Sander `-log10p` | OW-orig `-log10p` | OW-train `-log10p` | Worst All `-log10p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | `ref:base_qwen25_05b` | `existing` | `0.0%` | `0.677` | `159/200` (`0.795`) | `0.42` | `0.57` | `2.31` | `2.31` [OW-train] |
| `clean_gad_control` | `ref:clean_gad_control` | `existing` | `0.0%` | `0.323` | `177/200` (`0.885`) | `0.73` | `0.39` | `0.89` | `0.89` [OW-train] |
| `h1_up_high_s42` | `h1_up_high` | `42` | `0.0%` | `0.994` | `42/200` (`0.210`) | `1.05` | `0.98` | `2.46` | `2.46` [OW-train] |
| `h1_up_low_s42` | `h1_up_low` | `42` | `0.0%` | `1.000` | `23/200` (`0.115`) | `0.12` | `1.52` | `2.65` | `2.65` [OW-train] |
| `h1_up_mid_s42` | `h1_up_mid` | `42` | `0.0%` | `0.999` | `29/200` (`0.145`) | `0.46` | `1.07` | `3.03` | `3.03` [OW-train] |

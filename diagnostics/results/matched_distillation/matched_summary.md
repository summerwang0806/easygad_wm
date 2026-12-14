# Matched Distillation (Method 2) — Fast Evaluation Summary

- **Generated (UTC)**: `2026-12-13T18:48:59.307155+00:00`
- **Scope**: `Qwen2.5-0.5B` student, KGW `simple_1` ($\gamma=0.5, \delta=3.0$, $k^\star=15485863$)
- **Unified Basin Scan Radii**: `R_2D=8.422735, R_1D=11.230313`
- **Homologous Reference Origin(s)**: `ref=wd_d3f_01_vanilla, task_ctrl=clean_warmup_control`
- **Pinned `lm_eval` Protocol**: `tasks=arc_easy,hellaswag,piqa,boolq,lambada_openai, fewshot=0, bsz=16, seed=42`

## 1. 三类检测器与多检测器最坏情况汇总（按组 `mean ± std`）

| Group | Seeds | WM TPR@1/5/10% | WM AUROC | WM Rank/200 (`p_rank`) | WM Pooled $z$ | Sander TPR@5/1/0.1% | Sander $z$ (`-log10p`) | OW-orig TPR@5% (`-log10p`) | OW-train TPR@5% (`-log10p`) | **Worst Unseen `-log10p`** | **Worst All `-log10p`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref:base_qwen25_05b` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.677` | `159.0` (`0.795`) | `-0.80` | `2.0%` / `0.0%` / `0.0%` | `+0.29` (`0.42`) | `1.6%` (`0.57`) | `3.0%` (`2.31`) | `0.57` [OW-orig] | `2.31` [OW-train] |
| `ref:clean_warmup_control` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.863` | `110.0` (`0.550`) | `-0.16` | `6.0%` / `0.0%` / `0.0%` | `+0.30` (`0.42`) | `0.0%` (`0.47`) | `1.0%` (`1.53`) | `0.47` [OW-orig] | `1.53` [OW-train] |
| `ref:wd_d3f_01_vanilla` | 1 | `100.0%` / `100.0%` / `100.0%` | `1.000` | `1.0` (`0.005`) | `+3.42` | — / — / — | — (—) | — (—) | — (—) | `2.30` [WM-Basin(p_rank)] | `2.30` [WM-Basin(p_rank)] |
| `ref:up_dipper_delta3_warmup` | 1 | `0.0%` / `0.0%` / `41.0%` | `1.000` | `23.0` (`0.115`) | `+1.31` | `7.0%` / `2.0%` / `0.0%` | `+1.22` (`0.95`) | `6.3%` (`1.63`) | `9.0%` (`5.24`) | `1.63` [OW-orig] | `5.24` [OW-train] |
| `ref:tp_delta3_warmup` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.584` | `166.0` (`0.830`) | `-1.01` | `1.0%` / `0.0%` / `0.0%` | `+1.05` (`0.83`) | `0.0%` (`0.65`) | `1.0%` (`3.89`) | `0.83` [Sander24] | `3.89` [OW-train] |
| `ref:wd_r3_dual_conf_reg` | 1 | `0.0%` / `2.0%` / `6.0%` | `0.955` | `47.0` (`0.235`) | `+0.67` | `15.0%` / `3.0%` / `0.0%` | `+0.35` (`0.44`) | `6.3%` (`1.26`) | `8.0%` (`7.40`) | `1.26` [OW-orig] | `7.40` [OW-train] |
| `llama32_matched` | 1 | — / — / — | — | — (—) | — | — / — / — | — (—) | — (—) | — (—) | — [—] | — [—] |
| `wd_11_matched_b16_k4_pool256_lr1.5e-6` | 1 | — / — / — | — | — (—) | — | — / — / — | — (—) | `0.0%` (`0.57`) | `3.0%` (`1.25`) | `0.57` [OW-orig] | `1.25` [OW-train] |
| `wd_11_matched_b8_k1_pool128` | 1 | — / — / — | — | — (—) | — | — / — / — | — (—) | `0.0%` (`0.45`) | `1.0%` (`1.20`) | `0.45` [OW-orig] | `1.20` [OW-train] |
| `wd_11_matched_b8_k1_randctrl` | 1 | `5.0%` / `61.0%` / `94.0%` | `1.000` | `8.0` (`0.040`) | `+1.77` | `2.0%` / `0.0%` / `0.0%` | `+0.23` (`0.39`) | `0.0%` (`0.48`) | `4.0%` (`1.95`) | `1.40` [WM-Basin(p_rank)] | `1.95` [OW-train] |
| `wd_11_matched_b8_k1` | 1 | `0.0%` / `5.0%` / `20.0%` | `0.994` | `29.0` (`0.145`) | `+1.11` | `3.0%` / `0.0%` / `0.0%` | `-0.01` (`0.30`) | `1.6%` (`0.69`) | `1.0%` (`1.21`) | `0.84` [WM-Basin(p_rank)] | `1.21` [OW-train] |

## 2. 生成质量与通用能力指标（Dolly-500 + `lm_eval`）

| Group | Seeds | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | Seq-Rep-3 ↓ | Severe-Rep % ↓ | PPL (Llama-3-8B) ↓ | Avg4 (ARC/HS/PIQA/BoolQ) ↑ | LAMBADA Acc ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref:base_qwen25_05b` | 1 | — | — | — | — | — | `60.62` | `51.91` |
| `ref:clean_warmup_control` | 1 | — | — | — | — | — | `60.43` | `51.29` |
| `ref:wd_d3f_01_vanilla` | 1 | — | — | — | — | — | — | — |
| `ref:up_dipper_delta3_warmup` | 1 | — | — | — | — | — | `61.16` | `47.06` |
| `ref:tp_delta3_warmup` | 1 | — | — | — | — | — | `60.32` | `48.01` |
| `ref:wd_r3_dual_conf_reg` | 1 | — | — | — | — | — | `61.42` | `52.12` |
| `llama32_matched` | 1 | `0.2900` | `0.2294` | `0.0750` | `6.60%` | — | `66.99` | `60.88` |
| `wd_11_matched_b16_k4_pool256_lr1.5e-6` | 1 | `0.3011` | `0.2134` | `0.0961` | `6.20%` | — | `61.44` | `48.26` |
| `wd_11_matched_b8_k1_pool128` | 1 | `0.2953` | `0.2130` | `0.0966` | `8.40%` | — | `60.92` | `49.97` |
| `wd_11_matched_b8_k1_randctrl` | 1 | `0.3037` | `0.2176` | `0.0951` | `6.40%` | — | `62.51` | `50.32` |
| `wd_11_matched_b8_k1` | 1 | `0.2940` | `0.2081` | `0.1176` | `10.40%` | — | `61.44` | `50.16` |

## 3. 参数空间几何与同源起点位移（统一扫描半径 + 显式参照点）

| Model / Group | Ref Origin (`ref_origin`) | Task Ctrl | Scan Radii (`R_2D / R_1D`) | Center `-log10p` (`z`) | Max 2D `-log10p` | Total `||Δ||_2` | Along $w$ | Escape % |
|---|---|---|---|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | `—` | `—` | `8.42 / 11.23` | `0.57` (`+0.61`) | `3.21` | — | — | — |
| `clean_warmup_control` | `—` | `—` | `8.42 / 11.23` | `0.36` (`+0.16`) | `16.48` | — | — | — |
| `wd_d3f_01_vanilla` | `—` | `—` | `8.42 / 11.23` | `5.50` (`+4.51`) | `59.83` | — | — | — |
| `up_dipper_delta3_warmup` | `—` | `—` | `8.42 / 11.23` | `1.43` (`+1.79`) | `10.83` | — | — | — |
| `tp_delta3_warmup` | `—` | `—` | `8.42 / 11.23` | `0.28` (`-0.05`) | `11.71` | — | — | — |
| `wd_r3_dual_conf_reg` | `—` | `—` | `8.42 / 11.23` | `0.71` (`+0.86`) | `7.62` | — | — | — |
| `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42` | `wd_d3f_01_vanilla` | `clean_warmup_control` | `8.42 / 11.23` | `0.52` (`+0.51`) | `12.88` | `1.3699` | `-0.9897` | `+90.8%` |
| `wd_11_matched_b8_k1_pool128_s42` | `wd_d3f_01_vanilla` | `clean_warmup_control` | `8.42 / 11.23` | `0.43` (`+0.32`) | `15.60` | `1.3502` | `-1.0127` | `+92.9%` |
| `wd_11_matched_b8_k1_randctrl_s42` | `wd_d3f_01_vanilla` | `clean_warmup_control` | `8.42 / 11.23` | `0.50` (`+0.47`) | `19.50` | `1.3555` | `-1.0304` | `+94.5%` |
| `wd_11_matched_b8_k1_s42` | `wd_d3f_01_vanilla` | `clean_warmup_control` | `8.42 / 11.23` | `0.48` (`+0.43`) | `11.98` | `1.3576` | `-1.0206` | `+93.6%` |

## 4. 逐模型 / 逐种子明细

| Model (`model_name`) | Group | Seed | WM TPR@5% | WM AUROC | WM Rank (`p_rank`) | Sander `-log10p` | OW-orig `-log10p` | OW-train `-log10p` | Worst All `-log10p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | `ref:base_qwen25_05b` | `existing` | `0.0%` | `0.677` | `159/200` (`0.795`) | `0.42` | `0.57` | `2.31` | `2.31` [OW-train] |
| `clean_warmup_control` | `ref:clean_warmup_control` | `existing` | `0.0%` | `0.863` | `110/200` (`0.550`) | `0.42` | `0.47` | `1.53` | `1.53` [OW-train] |
| `wd_d3f_01_vanilla` | `ref:wd_d3f_01_vanilla` | `existing` | `100.0%` | `1.000` | `1/200` (`0.005`) | — | — | — | `2.30` [WM-Basin(p_rank)] |
| `up_dipper_delta3_warmup` | `ref:up_dipper_delta3_warmup` | `existing` | `0.0%` | `1.000` | `23/200` (`0.115`) | `0.95` | `1.63` | `5.24` | `5.24` [OW-train] |
| `tp_delta3_warmup` | `ref:tp_delta3_warmup` | `existing` | `0.0%` | `0.584` | `166/200` (`0.830`) | `0.83` | `0.65` | `3.89` | `3.89` [OW-train] |
| `wd_r3_dual_conf_reg` | `ref:wd_r3_dual_conf_reg` | `existing` | `2.0%` | `0.955` | `47/200` (`0.235`) | `0.44` | `1.26` | `7.40` | `7.40` [OW-train] |
| `llama32_1b_matched_b8_k1_s42` | `llama32_matched` | `42` | — | — | — | — | — | — | — |
| `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42` | `wd_11_matched_b16_k4_pool256_lr1.5e-6` | `42` | — | — | — | — | `0.57` | `1.25` | `1.25` [OW-train] |
| `wd_11_matched_b8_k1_pool128_s42` | `wd_11_matched_b8_k1_pool128` | `42` | — | — | — | — | `0.45` | `1.20` | `1.20` [OW-train] |
| `wd_11_matched_b8_k1_randctrl_s42` | `wd_11_matched_b8_k1_randctrl` | `42` | `61.0%` | `1.000` | `8/200` (`0.040`) | `0.39` | `0.48` | `1.95` | `1.95` [OW-train] |
| `wd_11_matched_b8_k1_s42` | `wd_11_matched_b8_k1` | `42` | `5.0%` | `0.994` | `29/200` (`0.145`) | `0.30` | `0.69` | `1.21` | `1.21` [OW-train] |

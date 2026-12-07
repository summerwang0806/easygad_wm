# Experiment 0: Clean-Warmup Baseline, WN Sign-Fix Refresh & Unified Protocol Summary

- **Generated (UTC)**: `2026-12-07T03:00:28.394482+00:00`
- **Scope**: `Qwen2.5-0.5B` student, KGW `simple_1` ($\gamma=0.5, \delta=3.0$, $k^\star=15485863$)
- **Clean-Warmup Status**: Reused completed results from `wm_basin/results/` & `baselines/results/lm_eval_all/` (read-only, zero redundant GPU re-run).
- **WN Sign-Bug Audit**: `wn_delta3_warmup_s2.5` and `wn_delta3_gad_s2.5` Open-Weight rows here use the fixed subtraction sign (`commit bb88aee`); original `wm_basin/results/open_weight_summary.*` left untouched.
- **Homologous Displacement Report**: see `diagnostics/results/exp0/homologous_displacement.md`.
- **Unified Basin Scan Radii**: `R_2D=8.422735, R_1D=11.230313`
- **Homologous Reference Origin(s)**: `ref=wd_d3f_01_vanilla, task_ctrl=clean_warmup_control`
- **Pinned `lm_eval` Protocol**: `tasks=arc_easy,hellaswag,piqa,boolq,lambada_openai, fewshot=0, bsz=16, seed=42`

## 1. 三类检测器与多检测器最坏情况汇总（按组 `mean ± std`）

| Group | Seeds | WM TPR@1/5/10% | WM AUROC | WM Rank/200 (`p_rank`) | WM Pooled $z$ | Sander TPR@5/1/0.1% | Sander $z$ (`-log10p`) | OW-orig TPR@5% (`-log10p`) | OW-train TPR@5% (`-log10p`) | **Worst Unseen `-log10p`** | **Worst All `-log10p`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref:base_qwen25_05b` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.677` | `159.0` (`0.795`) | `-0.80` | `2.0%` / `0.0%` / `0.0%` | `+0.29` (`0.42`) | `1.6%` (`0.57`) | `3.0%` (`2.31`) | `0.57` [OW-orig] | `2.31` [OW-train] |
| `ref:clean_warmup_control` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.863` | `110.0` (`0.550`) | `-0.16` | `6.0%` / `0.0%` / `0.0%` | `+0.30` (`0.42`) | `0.0%` (`0.47`) | `1.0%` (`1.53`) | `0.47` [OW-orig] | `1.53` [OW-train] |
| `ref:clean_gad_control` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.323` | `177.0` (`0.885`) | `-1.19` | `2.0%` / `1.0%` / `0.0%` | `+0.89` (`0.73`) | `0.0%` (`0.39`) | `2.0%` (`0.89`) | `0.73` [Sander24] | `0.89` [OW-train] |
| `ref:kgw_delta3_warmup` | 1 | `34.0%` / `99.0%` / `100.0%` | `1.000` | `4.0` (`0.020`) | `+2.47` | `87.0%` / `62.0%` / `31.0%` | `+1.28` (`1.00`) | `42.9%` (`8.30`) | `90.0%` (`22.04`) | `8.30` [OW-orig] | `22.04` [OW-train] |
| `ref:up_dipper_delta3_warmup` | 1 | `0.0%` / `0.0%` / `41.0%` | `1.000` | `23.0` (`0.115`) | `+1.31` | `7.0%` / `2.0%` / `0.0%` | `+1.22` (`0.95`) | `6.3%` (`1.63`) | `9.0%` (`5.24`) | `1.63` [OW-orig] | `5.24` [OW-train] |
| `ref:tp_delta3_warmup` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.584` | `166.0` (`0.830`) | `-1.01` | `1.0%` / `0.0%` / `0.0%` | `+1.05` (`0.83`) | `0.0%` (`0.65`) | `1.0%` (`3.89`) | `0.83` [Sander24] | `3.89` [OW-train] |
| `ref:wd_d3f_01_vanilla` | 1 | `100.0%` / `100.0%` / `100.0%` | `1.000` | `1.0` (`0.005`) | `+3.42` | — / — / — | — (—) | — (—) | — (—) | `2.30` [WM-Basin(p_rank)] | `2.30` [WM-Basin(p_rank)] |
| `ref:bl_b4_a1.0_delta3_sft` | 1 | `1.0%` / `26.0%` / `55.0%` | `0.998` | `15.0` (`0.075`) | `+1.55` | `62.0%` / `26.0%` / `5.0%` | `+0.89` (`0.73`) | `14.3%` (`3.64`) | `28.0%` (`9.42`) | `3.64` [OW-orig] | `9.42` [OW-train] |
| `ref:bl_sira_p25_delta3_sft` | 1 | `100.0%` / `100.0%` / `100.0%` | `1.000` | `1.0` (`0.005`) | `+3.19` | `88.0%` / `69.0%` / `31.0%` | `+1.53` (`1.20`) | `25.4%` (`5.95`) | `68.0%` (`13.34`) | `5.95` [OW-orig] | `13.34` [OW-train] |
| `ref:wd_r3_dual_conf_reg` | 1 | `0.0%` / `2.0%` / `6.0%` | `0.955` | `47.0` (`0.235`) | `+0.67` | `15.0%` / `3.0%` / `0.0%` | `+0.35` (`0.44`) | `6.3%` (`1.26`) | `8.0%` (`7.40`) | `1.26` [OW-orig] | `7.40` [OW-train] |
| `wn_delta3_gad_s2.5_ow_signfix` | 1 | — / — / — | — | — (—) | — | — / — / — | — (—) | `0.0%` (`0.05`) | `0.0%` (`0.47`) | `0.05` [OW-orig] | `0.47` [OW-train] |
| `wn_delta3_warmup_s2.5_ow_signfix` | 1 | — / — / — | — | — (—) | — | — / — / — | — (—) | `0.0%` (`0.00`) | `0.0%` (`0.20`) | `0.00` [OW-orig] | `0.20` [OW-train] |

## 2. 生成质量与通用能力指标（Dolly-500 + `lm_eval`）

| Group | Seeds | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | Seq-Rep-3 ↓ | Severe-Rep % ↓ | PPL (Llama-3-8B) ↓ | Avg4 (ARC/HS/PIQA/BoolQ) ↑ | LAMBADA Acc ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref:base_qwen25_05b` | 1 | — | — | — | — | — | `60.62` | `51.91` |
| `ref:clean_warmup_control` | 1 | — | — | — | — | — | `60.43` | `51.29` |
| `ref:clean_gad_control` | 1 | — | — | — | — | — | `61.20` | `53.93` |
| `ref:kgw_delta3_warmup` | 1 | — | — | — | — | — | `60.11` | `51.33` |
| `ref:up_dipper_delta3_warmup` | 1 | — | — | — | — | — | `61.16` | `47.06` |
| `ref:tp_delta3_warmup` | 1 | — | — | — | — | — | `60.32` | `48.01` |
| `ref:wd_d3f_01_vanilla` | 1 | — | — | — | — | — | — | — |
| `ref:bl_b4_a1.0_delta3_sft` | 1 | — | — | — | — | — | `61.69` | `51.15` |
| `ref:bl_sira_p25_delta3_sft` | 1 | — | — | — | — | — | `61.63` | `50.84` |
| `ref:wd_r3_dual_conf_reg` | 1 | — | — | — | — | — | `61.42` | `52.12` |
| `wn_delta3_gad_s2.5_ow_signfix` | 1 | — | — | — | — | — | — | — |
| `wn_delta3_warmup_s2.5_ow_signfix` | 1 | — | — | — | — | — | — | — |

## 3. 参数空间几何与同源起点位移（统一扫描半径 + 显式参照点）

| Model / Group | Ref Origin (`ref_origin`) | Task Ctrl | Scan Radii (`R_2D / R_1D`) | Center `-log10p` (`z`) | Max 2D `-log10p` | Total `||Δ||_2` | Along $w$ | Escape % |
|---|---|---|---|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | `—` | `—` | `8.42 / 11.23` | `0.57` (`+0.61`) | `3.21` | — | — | — |
| `clean_warmup_control` | `—` | `—` | `8.42 / 11.23` | `0.36` (`+0.16`) | `16.48` | — | — | — |
| `clean_gad_control` | `—` | `—` | `8.42 / 11.23` | `0.61` (`+0.69`) | `2.45` | — | — | — |
| `kgw_delta3_warmup` | `—` | `—` | `8.42 / 11.23` | `6.26` (`+4.87`) | `60.41` | — | — | — |
| `up_dipper_delta3_warmup` | `—` | `—` | `8.42 / 11.23` | `1.43` (`+1.79`) | `10.83` | — | — | — |
| `tp_delta3_warmup` | `—` | `—` | `8.42 / 11.23` | `0.28` (`-0.05`) | `11.71` | — | — | — |
| `wd_d3f_01_vanilla` | `—` | `—` | `8.42 / 11.23` | `5.50` (`+4.51`) | `59.83` | — | — | — |
| `bl_b4_a1.0_delta3_sft` | `—` | `—` | `8.42 / 11.23` | `2.41` (`+2.66`) | `32.09` | — | — | — |
| `bl_sira_p25_delta3_sft` | `—` | `—` | `8.42 / 11.23` | `4.69` (`+4.10`) | `51.09` | — | — | — |
| `wd_r3_dual_conf_reg` | `—` | `—` | `8.42 / 11.23` | `0.71` (`+0.86`) | `7.62` | — | — | — |

## 4. 逐模型 / 逐种子明细

| Model (`model_name`) | Group | Seed | WM TPR@5% | WM AUROC | WM Rank (`p_rank`) | Sander `-log10p` | OW-orig `-log10p` | OW-train `-log10p` | Worst All `-log10p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | `ref:base_qwen25_05b` | `existing` | `0.0%` | `0.677` | `159/200` (`0.795`) | `0.42` | `0.57` | `2.31` | `2.31` [OW-train] |
| `clean_warmup_control` | `ref:clean_warmup_control` | `existing` | `0.0%` | `0.863` | `110/200` (`0.550`) | `0.42` | `0.47` | `1.53` | `1.53` [OW-train] |
| `clean_gad_control` | `ref:clean_gad_control` | `existing` | `0.0%` | `0.323` | `177/200` (`0.885`) | `0.73` | `0.39` | `0.89` | `0.89` [OW-train] |
| `kgw_delta3_warmup` | `ref:kgw_delta3_warmup` | `existing` | `99.0%` | `1.000` | `4/200` (`0.020`) | `1.00` | `8.30` | `22.04` | `22.04` [OW-train] |
| `up_dipper_delta3_warmup` | `ref:up_dipper_delta3_warmup` | `existing` | `0.0%` | `1.000` | `23/200` (`0.115`) | `0.95` | `1.63` | `5.24` | `5.24` [OW-train] |
| `tp_delta3_warmup` | `ref:tp_delta3_warmup` | `existing` | `0.0%` | `0.584` | `166/200` (`0.830`) | `0.83` | `0.65` | `3.89` | `3.89` [OW-train] |
| `wd_d3f_01_vanilla` | `ref:wd_d3f_01_vanilla` | `existing` | `100.0%` | `1.000` | `1/200` (`0.005`) | — | — | — | `2.30` [WM-Basin(p_rank)] |
| `bl_b4_a1.0_delta3_sft` | `ref:bl_b4_a1.0_delta3_sft` | `existing` | `26.0%` | `0.998` | `15/200` (`0.075`) | `0.73` | `3.64` | `9.42` | `9.42` [OW-train] |
| `bl_sira_p25_delta3_sft` | `ref:bl_sira_p25_delta3_sft` | `existing` | `100.0%` | `1.000` | `1/200` (`0.005`) | `1.20` | `5.95` | `13.34` | `13.34` [OW-train] |
| `wd_r3_dual_conf_reg` | `ref:wd_r3_dual_conf_reg` | `existing` | `2.0%` | `0.955` | `47/200` (`0.235`) | `0.44` | `1.26` | `7.40` | `7.40` [OW-train] |
| `wn_delta3_gad_s2.5` | `wn_delta3_gad_s2.5_ow_signfix` | `42` | — | — | — | — | `0.05` | `0.47` | `0.47` [OW-train] |
| `wn_delta3_warmup_s2.5` | `wn_delta3_warmup_s2.5_ow_signfix` | `42` | — | — | — | — | `0.00` | `0.20` | `0.20` [OW-train] |

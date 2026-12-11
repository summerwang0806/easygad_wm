# Unified Pure-PyTorch fp32 SFT Suite (Global Token-Mean, T=1.0)

- **Generated (UTC)**: `2026-12-10T17:30:36.323212+00:00`
- **Scope**: `Qwen2.5-0.5B` student, KGW `simple_1` ($\gamma=0.5, \delta=3.0$, $k^\star=15485863$)
- **Unified Basin Scan Radii**: `R_2D=8.422735, R_1D=11.230313`
- **Homologous Reference Origin(s)**: `ref=sft_u_vanilla_s42, task_ctrl=sft_u_clean_s42`
- **Pinned `lm_eval` Protocol**: `tasks=arc_easy,hellaswag,piqa,boolq,lambada_openai, fewshot=0, bsz=16, seed=42`

## 1. 三类检测器与多检测器最坏情况汇总（按组 `mean ± std`）

| Group | Seeds | WM TPR@1/5/10% | WM AUROC | WM Rank/200 (`p_rank`) | WM Pooled $z$ | Sander TPR@5/1/0.1% | Sander $z$ (`-log10p`) | OW-orig TPR@5% (`-log10p`) | OW-train TPR@5% (`-log10p`) | **Worst Unseen `-log10p`** | **Worst All `-log10p`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref:base_qwen25_05b` | 1 | `0.0%` / `0.0%` / `0.0%` | `0.677` | `159.0` (`0.795`) | `-0.80` | `2.0%` / `0.0%` / `0.0%` | `+0.29` (`0.42`) | `1.6%` (`0.57`) | `3.0%` (`2.31`) | `0.57` [OW-orig] | `2.31` [OW-train] |
| `ref:wd_r3_dual_conf_reg` | 1 | `0.0%` / `2.0%` / `6.0%` | `0.955` | `47.0` (`0.235`) | `+0.67` | `15.0%` / `3.0%` / `0.0%` | `+0.35` (`0.44`) | `6.3%` (`1.26`) | `8.0%` (`7.40`) | `1.26` [OW-orig] | `7.40` [OW-train] |
| `sft_u_clean` | 1 | — / — / — | — | — (—) | — | — / — / — | — (—) | `0.0%` (`0.49`) | `3.0%` (`1.47`) | `0.49` [OW-orig] | `1.47` [OW-train] |
| `sft_u_vanilla` | 1 | — / — / — | — | — (—) | — | — / — / — | — (—) | `44.4%` (`8.11`) | `89.0%` (`21.20`) | `8.11` [OW-orig] | `21.20` [OW-train] |
| `wd_11_matched_b8_k1_randctrl` | 1 | `5.0%` / `61.0%` / `94.0%` | `1.000` | `8.0` (`0.040`) | `+1.77` | `2.0%` / `0.0%` / `0.0%` | `+0.23` (`0.39`) | `0.0%` (`0.48`) | `4.0%` (`1.95`) | `1.40` [WM-Basin(p_rank)] | `1.95` [OW-train] |
| `wd_11_matched_b8_k1` | 1 | `0.0%` / `5.0%` / `20.0%` | `0.994` | `29.0` (`0.145`) | `+1.11` | `3.0%` / `0.0%` / `0.0%` | `-0.01` (`0.30`) | `1.6%` (`0.69`) | `1.0%` (`1.21`) | `0.84` [WM-Basin(p_rank)] | `1.21` [OW-train] |

## 2. 生成质量与通用能力指标（Dolly-500 + `lm_eval`）

| Group | Seeds | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | Seq-Rep-3 ↓ | Severe-Rep % ↓ | PPL (Llama-3-8B) ↓ | Avg4 (ARC/HS/PIQA/BoolQ) ↑ | LAMBADA Acc ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref:base_qwen25_05b` | 1 | — | — | — | — | — | `60.62` | `51.91` |
| `ref:wd_r3_dual_conf_reg` | 1 | — | — | — | — | — | `61.42` | `52.12` |
| `sft_u_clean` | 1 | `0.3141` | `0.2114` | `0.1093` | `11.00%` | — | `61.52` | `51.52` |
| `sft_u_vanilla` | 1 | `0.3059` | `0.2089` | `0.1347` | `11.80%` | — | `61.06` | `50.79` |
| `wd_11_matched_b8_k1_randctrl` | 1 | `0.3037` | `0.2176` | `0.0951` | `6.40%` | — | `62.51` | `50.32` |
| `wd_11_matched_b8_k1` | 1 | `0.2940` | `0.2081` | `0.1176` | `10.40%` | — | `61.44` | `50.16` |

## 3. 参数空间几何与同源起点位移（统一扫描半径 + 显式参照点）

| Model / Group | Ref Origin (`ref_origin`) | Task Ctrl | Scan Radii (`R_2D / R_1D`) | Center `-log10p` (`z`) | Max 2D `-log10p` | Total `||Δ||_2` | Along $w$ | Escape % |
|---|---|---|---|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | `—` | `—` | `8.42 / 11.23` | `0.57` (`+0.61`) | `3.21` | — | — | — |
| `wd_r3_dual_conf_reg` | `—` | `—` | `8.42 / 11.23` | `0.71` (`+0.86`) | `7.62` | — | — | — |
| `sft_u_clean_s42` | `sft_u_vanilla_s42` | `sft_u_clean_s42` | `8.42 / 11.23` | `0.44` (`+0.35`) | `13.19` | `1.2433` | `-1.0857` | `+100.0%` |
| `sft_u_vanilla_s42` | `sft_u_vanilla_s42` | `sft_u_clean_s42` | `8.42 / 11.23` | `6.22` (`+4.85`) | `82.92` | `0.0000` | `+0.0000` | `-0.0%` |
| `wd_11_matched_b8_k1_randctrl_s42` | `sft_u_vanilla_s42` | `sft_u_clean_s42` | `8.42 / 11.23` | `0.50` (`+0.47`) | `15.97` | `1.3802` | `-1.0321` | `+95.1%` |
| `wd_11_matched_b8_k1_s42` | `sft_u_vanilla_s42` | `sft_u_clean_s42` | `8.42 / 11.23` | `0.48` (`+0.43`) | `13.72` | `1.3803` | `-1.0211` | `+94.1%` |

## 4. 逐模型 / 逐种子明细

| Model (`model_name`) | Group | Seed | WM TPR@5% | WM AUROC | WM Rank (`p_rank`) | Sander `-log10p` | OW-orig `-log10p` | OW-train `-log10p` | Worst All `-log10p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | `ref:base_qwen25_05b` | `existing` | `0.0%` | `0.677` | `159/200` (`0.795`) | `0.42` | `0.57` | `2.31` | `2.31` [OW-train] |
| `wd_r3_dual_conf_reg` | `ref:wd_r3_dual_conf_reg` | `existing` | `2.0%` | `0.955` | `47/200` (`0.235`) | `0.44` | `1.26` | `7.40` | `7.40` [OW-train] |
| `sft_u_clean_s42` | `sft_u_clean` | `42` | — | — | — | — | `0.49` | `1.47` | `1.47` [OW-train] |
| `sft_u_vanilla_s42` | `sft_u_vanilla` | `42` | — | — | — | — | `8.11` | `21.20` | `21.20` [OW-train] |
| `wd_11_matched_b8_k1_randctrl_s42` | `wd_11_matched_b8_k1_randctrl` | `42` | `61.0%` | `1.000` | `8/200` (`0.040`) | `0.39` | `0.48` | `1.95` | `1.95` [OW-train] |
| `wd_11_matched_b8_k1_s42` | `wd_11_matched_b8_k1` | `42` | `5.0%` | `0.994` | `29/200` (`0.145`) | `0.30` | `0.69` | `1.21` | `1.21` [OW-train] |

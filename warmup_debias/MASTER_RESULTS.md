# Warmup Debiasing 全面评测总表（KGW $\gamma=0.5, \delta=3.0$）

> 每次新方法跑完自动更新本表；重型多卡指标（Qwen3-32B Judge / MT-Bench / 下游全套 / 3D 盆地图）在 Tier 2 批次补齐并自动填入。

## 一、水印去除与防入盆指标（WM-Basin 100×450 黑盒审计 + Dolly-500 KGW 检测）

| 实验 (`exp_name`) | 方案说明 | `WM TPR@5%` ↓ | `WM TPR@1%` ↓ | `WM AUROC` *(近0.5)* | `WM Rank` | `WM z` | `S(k*)` | `KGW AUROC` *(近0.5)* | `KGW p≤0.05(dd)` ↓ | `10k-tok p` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean_gad_control` | Baseline: Clean-GAD | 0.0% | 0.0% | *(neg)* | 177/200 | -1.19 | +0.0250 | — | — | — |
| `kgw_delta3_warmup` | Baseline: KGW-Warmup (verl) | 99.0% | 34.0% | 1.000 | 4/200 | +2.47 | -0.0115 | — | — | — |
| `up_dipper_delta3_warmup` | Baseline: UP-DIPPER Warmup | 0.0% | 0.0% | 1.000 | 23/200 | +1.31 | -0.0557 | — | — | — |
| `tp_delta3_warmup` | Baseline: TP Warmup | 0.0% | 0.0% | 0.584 | 166/200 | -1.01 | -0.0845 | — | — | — |
| `wd_d3f_01_vanilla` | R1: Vanilla SFT (ctrl) | 100.0% | 100.0% | 1.000 | 1/200 | +3.42 | +0.3399 | 0.6875 | 16.80% | 1.1236e-08 |
| `wd_d3f_02_poe_uncond` | R1: Prompt-Blind PoE (a=1.0, blr=5e-6) | 0.0% | 0.0% | 0.971 | 52/200 | +0.65 | +0.0310 | 0.5089 | 4.20% | 0.989922 |
| `wd_d3f_03_lexical_sink` | R1: Local Lexical Sink | 100.0% | 100.0% | 1.000 | 1/200 | +3.37 | +0.3458 | 0.6850 | 14.00% | 6.68844e-13 |
| `wd_d3f_04_cross_loss_sam` | R1: Cross-Loss SAM (rho=0.05) | 100.0% | 100.0% | 1.000 | 1/200 | +3.19 | +0.3204 | 0.6564 | 14.00% | 1.59863e-08 |
| `wd_d3f_05_curv_adamw` | R1: Curv-AdamW (b=2.0, lr=1e-6) | 0.0% | 0.0% | 0.687 | 156/200 | -0.66 | +0.1981 | 0.4734 | 2.60% | 0.999998 |
| `wd_d3f_06_head_sam` | R1: Output-Head SAM | 100.0% | 99.0% | 1.000 | 1/200 | +2.98 | +0.2556 | 0.6824 | 16.40% | 1.62364e-20 |
| `wd_d3f_07_entropy_kl` | R1: Entropy-KL Anchor | 91.0% | 67.0% | 1.000 | 1/200 | +2.76 | +0.2507 | 0.5805 | 10.00% | 0.316534 |
| `wd_r2_curv_b2_lr3e6` | R2: Curv-AdamW (b=2.0, lr=3e-6) | 0.0% | 0.0% | 0.987 | 41/200 | +0.91 | +0.1990 | 0.4783 | 2.60% | 0.998957 |
| `wd_r2_curv_b1_lr2e6` | R2: Curv-AdamW (b=1.0, lr=2e-6) | 2.0% | 0.0% | 0.999 | 29/200 | +1.17 | +0.2096 | 0.4842 | 3.40% | 0.978485 |
| `wd_r2_poe_a04` | R2: PoE (a=0.4, blr=5e-6) | 98.0% | 89.0% | 1.000 | 1/200 | +2.76 | +0.2910 | — | — | — |
| `wd_r2_poe_blr1e6_a07` | R2: PoE (a=0.7, blr=1e-6) | 43.0% | 11.0% | 0.999 | 10/200 | +1.65 | +0.1858 | 0.5800 | 7.20% | 0.926481 |
| `wd_r2_poe03_curv_b15_lr25e6` | R2: Combo PoE(0.3)+Curv(1.5, 2.5e-6) | 0.0% | 0.0% | 0.954 | 69/200 | +0.47 | +0.1590 | 0.4687 | 3.80% | 1 |
| `wd_r3_auto_wiener_curv` | R3: Auto-Wiener-Curv (0-hp, lr=1e-6) | 100.0% | 100.0% | 1.000 | 1/200 | +3.40 | +0.3406 | 0.7040 | 20.40% | 8.30435e-06 |
| `wd_r3_auto_sqrt_curv` | R3: Auto-Sqrt-Curv (0-hp, lr=1e-6) | 100.0% | 100.0% | 1.000 | 1/200 | +3.40 | +0.3399 | 0.6754 | 18.00% | 7.90393e-13 |
| `wd_r3_auto_proj_curv` | R3: Auto-Proj-Curv (Route1 Full, 0-hp) | 100.0% | 100.0% | 1.000 | 1/200 | +3.45 | +0.3396 | 0.7144 | 25.00% | 8.61066e-18 |
| `wd_r3_dual_adaptive_poe` | R3: Dual AdaptivePoE+Curv (Route2a, 0-hp) | 13.0% | 0.0% | 0.994 | 20/200 | +1.23 | +0.1664 | 0.5503 | 7.20% | 0.722415 |
| `wd_r3_dual_conf_reg` | R3: Dual ConfReg+Curv (Route2b, 0-hp) | 2.0% | 0.0% | 0.955 | 47/200 | +0.67 | +0.0273 | 0.5171 | 5.00% | 0.848507 |
| `wd_r3_abl_pure_conf_reg` | R3-Abl: Pure ConfReg (no Curv) | 4.0% | 0.0% | 0.951 | 45/200 | +0.72 | +0.0235 | 0.5085 | 5.40% | 1 |
| `wd_r3_abl_no_bias_gate` | R3-Abl: Only u_t Soften (no Bias Gate) | 11.0% | 1.0% | 0.980 | 23/200 | +1.16 | +0.0436 | 0.5144 | 4.40% | 0.99676 |
| `wd_r3_abl_no_u_gate` | R3-Abl: Hard Bias Gate (no u_t Gate) | 0.0% | 0.0% | 0.401 | 187/200 | -1.49 | +0.0048 | 0.4947 | 3.80% | 1 |

## 二、文本生成质量指标（Dolly-500 对齐 Excel Baseline）

| 实验 (`exp_name`) | 方案说明 | `ROUGE-L (14B)` ↑ | `ROUGE-L (Human)` ↑ | `Seq-Rep-3` ↓ | `严重重复率` ↓ | `PPL (Llama-3-8B)` ↓ | `32B Judge Win-Rate` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean_gad_control` | Baseline: Clean-GAD | — | — | — | — | — | *(Tier 2)* |
| `kgw_delta3_warmup` | Baseline: KGW-Warmup (verl) | — | — | — | — | — | *(Tier 2)* |
| `up_dipper_delta3_warmup` | Baseline: UP-DIPPER Warmup | — | — | — | — | — | *(Tier 2)* |
| `tp_delta3_warmup` | Baseline: TP Warmup | — | — | — | — | — | *(Tier 2)* |
| `wd_d3f_01_vanilla` | R1: Vanilla SFT (ctrl) | 0.3209 | 0.2194 | 10.24% | 9.40% | — | *(Tier 2)* |
| `wd_d3f_02_poe_uncond` | R1: Prompt-Blind PoE (a=1.0, blr=5e-6) | 0.2437 | 0.1545 | 18.52% | 19.80% | — | *(Tier 2)* |
| `wd_d3f_03_lexical_sink` | R1: Local Lexical Sink | 0.3070 | 0.2078 | 11.10% | 9.80% | — | *(Tier 2)* |
| `wd_d3f_04_cross_loss_sam` | R1: Cross-Loss SAM (rho=0.05) | 0.3216 | 0.2263 | 11.56% | 11.80% | — | *(Tier 2)* |
| `wd_d3f_05_curv_adamw` | R1: Curv-AdamW (b=2.0, lr=1e-6) | 0.2697 | 0.2009 | 9.75% | 9.20% | — | *(Tier 2)* |
| `wd_d3f_06_head_sam` | R1: Output-Head SAM | 0.3188 | 0.2192 | 14.81% | 14.20% | — | *(Tier 2)* |
| `wd_d3f_07_entropy_kl` | R1: Entropy-KL Anchor | 0.2887 | 0.2246 | 9.62% | 8.60% | — | *(Tier 2)* |
| `wd_r2_curv_b2_lr3e6` | R2: Curv-AdamW (b=2.0, lr=3e-6) | 0.2859 | 0.2094 | 9.25% | 8.00% | 2.35 | *(Tier 2)* |
| `wd_r2_curv_b1_lr2e6` | R2: Curv-AdamW (b=1.0, lr=2e-6) | 0.2899 | 0.2092 | 10.25% | 9.00% | 2.36 | *(Tier 2)* |
| `wd_r2_poe_a04` | R2: PoE (a=0.4, blr=5e-6) | — | — | — | — | — | *(Tier 2)* |
| `wd_r2_poe_blr1e6_a07` | R2: PoE (a=0.7, blr=1e-6) | 0.2954 | 0.1995 | 12.38% | 12.40% | 2.20 | *(Tier 2)* |
| `wd_r2_poe03_curv_b15_lr25e6` | R2: Combo PoE(0.3)+Curv(1.5, 2.5e-6) | 0.2831 | 0.2162 | 11.13% | 10.60% | 2.21 | *(Tier 2)* |
| `wd_r3_auto_wiener_curv` | R3: Auto-Wiener-Curv (0-hp, lr=1e-6) | 0.3211 | 0.2183 | 10.78% | 10.20% | 2.45 | *(Tier 2)* |
| `wd_r3_auto_sqrt_curv` | R3: Auto-Sqrt-Curv (0-hp, lr=1e-6) | 0.3197 | 0.2204 | 11.33% | 10.00% | 2.41 | *(Tier 2)* |
| `wd_r3_auto_proj_curv` | R3: Auto-Proj-Curv (Route1 Full, 0-hp) | 0.3224 | 0.2196 | 10.56% | 10.00% | 2.55 | *(Tier 2)* |
| `wd_r3_dual_adaptive_poe` | R3: Dual AdaptivePoE+Curv (Route2a, 0-hp) | 0.2940 | 0.2018 | 11.87% | 9.80% | 2.18 | *(Tier 2)* |
| `wd_r3_dual_conf_reg` | R3: Dual ConfReg+Curv (Route2b, 0-hp) | 0.2639 | 0.2294 | 11.68% | 11.40% | 1.69 | *(Tier 2)* |
| `wd_r3_abl_pure_conf_reg` | R3-Abl: Pure ConfReg (no Curv) | 0.2628 | 0.2307 | 12.25% | 13.60% | 1.63 | *(Tier 2)* |
| `wd_r3_abl_no_bias_gate` | R3-Abl: Only u_t Soften (no Bias Gate) | 0.2635 | 0.2282 | 10.93% | 10.40% | 1.71 | *(Tier 2)* |
| `wd_r3_abl_no_u_gate` | R3-Abl: Hard Bias Gate (no u_t Gate) | 0.2419 | 0.2124 | 15.17% | 16.20% | 1.58 | *(Tier 2)* |

## 三、模型通用能力与白盒盆地几何（下游 7 基准 + 3D 盆地图）

| 实验 (`exp_name`) | `ARC-Easy` ↑ | `HellaSwag` ↑ | `PIQA` ↑ | `BoolQ` ↑ | `LAMBADA` ↑ | `SQuAD F1` ↑ | `MT-Bench` ↑ | `Basin center z / max` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean_gad_control` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `kgw_delta3_warmup` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `up_dipper_delta3_warmup` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `tp_delta3_warmup` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_d3f_01_vanilla` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_d3f_02_poe_uncond` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_d3f_03_lexical_sink` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_d3f_04_cross_loss_sam` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_d3f_05_curv_adamw` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_d3f_06_head_sam` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_d3f_07_entropy_kl` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r2_curv_b2_lr3e6` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r2_curv_b1_lr2e6` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r2_poe_a04` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r2_poe_blr1e6_a07` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r2_poe03_curv_b15_lr25e6` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r3_auto_wiener_curv` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r3_auto_sqrt_curv` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r3_auto_proj_curv` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r3_dual_adaptive_poe` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r3_dual_conf_reg` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r3_abl_pure_conf_reg` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r3_abl_no_bias_gate` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |
| `wd_r3_abl_no_u_gate` | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* | *(Tier 2)* |

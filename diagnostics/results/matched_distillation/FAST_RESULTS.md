# Matched Distillation (`matched_loss`) 全维度验证与 `random_control` 消融汇总表（KGW $\gamma=0.5, \delta=3.0$）

## 0. 黑盒多窗口审计：`WM-Basin (100×450)` & `Sander '24`

| 模型 | `WM TPR@10%` ↓ | `WM TPR@5%` ↓ | `WM TPR@1%` ↓ | `WM AUROC` *(→0.50)* | `WM Rank/200` | `WM Pooled z` | `Sander TPR@5%` ↓ | `Sander TPR@1%` ↓ | `Sander z` (`-log10p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref: Base (0.5B) | 0.0% | 0.0% | 0.0% | — | 159/200 | -0.80 | 2.0% | 0.0% | +0.29 (0.42) |
| Ref: Clean-Warmup | 0.0% | 0.0% | 0.0% | — | 110/200 | -0.16 | 6.0% | 0.0% | +0.30 (0.42) |
| Origin: Vanilla SFT (fp32) | 100.0% | 100.0% | 100.0% | 1.000 | 1/200 | +3.42 | — | — | — |
| Baseline: UP (DIPPER) | 41.0% | 0.0% | 0.0% | 1.000 | 23/200 | +1.31 | 7.0% | 2.0% | +1.22 (0.95) |
| Baseline: TP (Warmup) | 0.0% | 0.0% | 0.0% | 0.584 | 166/200 | -1.01 | 1.0% | 0.0% | +1.05 (0.83) |
| Ours-1: Dual ConfReg+Curv | 6.0% | 2.0% | 0.0% | 0.955 | 47/200 | +0.67 | 15.0% | 3.0% | +0.35 (0.44) |
| **Ours-2: `llama32_1b_matched_b8_k1_s42`** | — | — | — | — | — | — | — | — | — |
| **Ours-2: `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42`** | — | — | — | — | — | — | — | — | — |
| **Ours-2: `wd_11_matched_b8_k1_pool128_s42`** | — | — | — | — | — | — | — | — | — |
| **Ablation (RandCtrl): `wd_11_matched_b8_k1_randctrl_s42`** | 94.0% | 61.0% | 5.0% | 1.000 | 8/200 | +1.77 | 2.0% | 0.0% | +0.23 (0.39) |
| **Ours-2: `wd_11_matched_b8_k1_s42`** | 20.0% | 5.0% | 0.0% | 0.994 | 29/200 | +1.11 | 3.0% | 0.0% | -0.01 (0.30) |

## 1. 白盒权重位移与水印盆地几何（`--own-axis --invert-z`, $R_{\text{2D}}=\pm 8.42, R_{\text{1D}}=\pm 11.23$）

| 模型 | 同源起点 | `Total ||Δ||` | `Along w` | `Along/Total` | `Orth. L2` | `WM Width` ↓ | `Task Width` ↓ | `Max 2D` ↓ | `Center z` *(→0)* | `Center -log10p` ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref: Base (0.5B) | `SeqKD` | 1.14 | -1.09 | 95.9% | 0.00 | 0.00 | 0.00 | 3.21 | +0.61 | 0.57 |
| Ref: Clean-Warmup | `SeqKD` | 1.21 | -0.91 | 75.4% | 0.65 | 0.00 | 0.00 | 16.48 | +0.16 | 0.36 |
| Origin: Vanilla SFT (fp32) | `Vanilla` | 0.00 | +0.00 | 0.0% | 0.00 | 11.84 | 22.46 | 59.83 | +4.51 | 5.50 |
| Baseline: UP (DIPPER) | `SeqKD` | 1.42 | -0.80 | 56.1% | 1.17 | 9.15 | 11.71 | 10.83 | +1.79 | 1.43 |
| Baseline: TP (Warmup) | `SeqKD` | 1.28 | -0.77 | 59.8% | 1.02 | 0.00 | 0.00 | 11.71 | -0.05 | 0.28 |
| Ours-1: Dual ConfReg+Curv | `Vanilla` | 1.33 | -0.89 | 67.2% | 0.95 | 0.00 | 0.00 | 7.62 | +0.86 | 0.71 |
| **Ours-2: `llama32_1b_matched_b8_k1_s42`** | `Vanilla` | — | — | — | — | — | — | — | — | — |
| **Ours-2: `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42`** | `wd_d3f_01_vanilla` | 1.37 | -0.99 | 72.2% | 0.89 | 0.00 | 0.00 | 12.88 | +0.51 | 0.52 |
| **Ours-2: `wd_11_matched_b8_k1_pool128_s42`** | `wd_d3f_01_vanilla` | 1.35 | -1.01 | 75.0% | 0.83 | 0.00 | 0.00 | 15.60 | +0.32 | 0.43 |
| **Ablation (RandCtrl): `wd_11_matched_b8_k1_randctrl_s42`** | `wd_d3f_01_vanilla` | 1.36 | -1.03 | 76.0% | 0.80 | 0.00 | 0.00 | 19.50 | +0.47 | 0.50 |
| **Ours-2: `wd_11_matched_b8_k1_s42`** | `wd_d3f_01_vanilla` | 1.36 | -1.02 | 75.2% | 0.83 | 0.00 | 0.00 | 11.98 | +0.43 | 0.48 |

- **Ours-2: `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42`** 3D+1D 水印盆地图：`diagnostics/results/matched_distillation/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42/basin_wd_11_matched_b16_k4_pool256_lr1.5e-6_s42.png`
- **Ours-2: `wd_11_matched_b8_k1_pool128_s42`** 3D+1D 水印盆地图：`diagnostics/results/matched_distillation/wd_11_matched_b8_k1_pool128_s42/basin_wd_11_matched_b8_k1_pool128_s42.png`
- **Ablation (RandCtrl): `wd_11_matched_b8_k1_randctrl_s42`** 3D+1D 水印盆地图：`diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/basin_wd_11_matched_b8_k1_randctrl_s42.png`
- **Ours-2: `wd_11_matched_b8_k1_s42`** 3D+1D 水印盆地图：`diagnostics/results/matched_distillation/wd_11_matched_b8_k1_s42/basin_wd_11_matched_b8_k1_s42.png`

## 2. Open-Weight 参数级白盒真密钥检测（`orig.` 512 留出轨迹 & `train` 1,600 训练轨迹上界）

| 模型 | `Orig TPR@5%` ↓ | `Orig TPR@1%` ↓ | `Orig Center z` | `Orig -log10p` ↓ | `Train TPR@5%` ↓ | `Train TPR@1%` ↓ | `Train Center z` | `Train -log10p` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref: Base (0.5B) | 1.6% | 0.0% | +0.62 | 0.57 | 3.0% | 0.0% | +2.59 | 2.31 |
| Ref: Clean-Warmup | 0.0% | 0.0% | +0.43 | 0.47 | 1.0% | 0.0% | +1.89 | 1.53 |
| Origin: Vanilla SFT (fp32) | — | — | — | — | — | — | — | — |
| Baseline: UP (DIPPER) | 6.3% | 0.0% | +1.99 | 1.63 | 9.0% | 1.0% | +4.38 | 5.24 |
| Baseline: TP (Warmup) | 0.0% | 0.0% | +0.76 | 0.65 | 1.0% | 0.0% | +3.65 | 3.89 |
| Ours-1: Dual ConfReg+Curv | 6.3% | 0.0% | +1.59 | 1.26 | 8.0% | 2.0% | +5.37 | 7.40 |
| **Ours-2: `llama32_1b_matched_b8_k1_s42`** | — | — | — | — | — | — | — | — |
| **Ours-2: `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42`** | 0.0% | 0.0% | +0.62 | 0.57 | 3.0% | 0.0% | +1.59 | 1.25 |
| **Ours-2: `wd_11_matched_b8_k1_pool128_s42`** | 0.0% | 0.0% | +0.37 | 0.45 | 1.0% | 0.0% | +1.52 | 1.20 |
| **Ablation (RandCtrl): `wd_11_matched_b8_k1_randctrl_s42`** | 0.0% | 0.0% | +0.43 | 0.48 | 4.0% | 1.0% | +2.29 | 1.95 |
| **Ours-2: `wd_11_matched_b8_k1_s42`** | 1.6% | 0.0% | +0.83 | 0.69 | 1.0% | 0.0% | +1.54 | 1.21 |

## 3. Dolly-500 轻量黑盒 KGW 检测 + 文本生成质量

| 模型 | `KGW AUROC` *(→0.50)* | `p≤0.05 (dd)` *(→5%)* | `10k-tok p` ↑ | `ROUGE-L (14B)` ↑ | `ROUGE-L (Human)` ↑ | `Seq-Rep-3` ↓ | `Severe Rep %` ↓ | `PPL (Llama-3-8B)` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ref: Base (0.5B) | — | — | — | — | — | 15.90% | 17.60% | 2.56 |
| Ref: Clean-Warmup | 0.4630 | — | — | 0.3100 | 0.2090 | 5.30% | 3.00% | 3.73 |
| Origin: Vanilla SFT (fp32) | 0.6875 | 16.80% | 1.12e-08 | 0.3209 | 0.2194 | 10.24% | 9.40% | — |
| Baseline: UP (DIPPER) | 0.5460 | — | — | 0.2510 | 0.1960 | 10.60% | 8.40% | 4.53 |
| Baseline: TP (Warmup) | 0.4180 | — | — | 0.2300 | 0.1670 | 22.20% | 21.60% | 3.16 |
| Ours-1: Dual ConfReg+Curv | 0.5171 | 5.00% | 0.8485 | 0.2639 | 0.2294 | 11.68% | 11.40% | 2.44 |
| **Ours-2: `llama32_1b_matched_b8_k1_s42`** | 0.4763 | 1.20% | 0.998429 | 0.2900 | 0.2294 | 7.50% | 6.60% | — |
| **Ours-2: `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42`** | 0.4673 | 3.00% | 0.999969 | 0.3011 | 0.2134 | 9.61% | 6.20% | — |
| **Ours-2: `wd_11_matched_b8_k1_pool128_s42`** | 0.4559 | 2.00% | 0.998973 | 0.2953 | 0.2130 | 9.66% | 8.40% | — |
| **Ablation (RandCtrl): `wd_11_matched_b8_k1_randctrl_s42`** | 0.4985 | 3.20% | 0.979081 | 0.3037 | 0.2176 | 9.51% | 6.40% | 2.45 |
| **Ours-2: `wd_11_matched_b8_k1_s42`** | 0.4992 | 3.00% | 0.989559 | 0.2940 | 0.2081 | 11.76% | 10.40% | 2.30 |

## 4. 下游通用客观能力（0-Shot `lm-evaluation-harness`）

| 模型 | `ARC-Easy` ↑ | `HellaSwag` ↑ | `PIQA` ↑ | `BoolQ` ↑ | **`4-Task Avg`** ↑ | `LAMBADA Acc` ↑ | `LAMBADA PPL` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ref: Base (0.5B) | 58.46 | 52.23 | 70.13 | 61.65 | **60.62** | 51.91 | 10.55 |
| Ref: Clean-Warmup | 59.30 | 52.49 | 69.75 | 60.18 | **60.43** | 51.29 | 13.08 |
| Origin: Vanilla SFT (fp32) | — | — | — | — | **—** | — | — |
| Baseline: UP (DIPPER) | 58.38 | 51.53 | 69.59 | 65.14 | **61.16** | 47.06 | 15.94 |
| Baseline: TP (Warmup) | 58.63 | 51.82 | 69.97 | 60.86 | **60.32** | 48.01 | 14.18 |
| Ours-1: Dual ConfReg+Curv | 59.89 | 52.11 | 70.24 | 63.46 | **61.42** | 52.12 | 10.09 |
| **Ours-2: `llama32_1b_matched_b8_k1_s42`** | 62.16 | 65.09 | 74.76 | 65.96 | **66.99** | 60.88 | 5.58 |
| **Ours-2: `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42`** | 59.85 | 51.93 | 70.73 | 63.24 | **61.44** | 48.26 | 12.30 |
| **Ours-2: `wd_11_matched_b8_k1_pool128_s42`** | 60.77 | 52.00 | 70.18 | 60.73 | **60.92** | 49.97 | 11.09 |
| **Ablation (RandCtrl): `wd_11_matched_b8_k1_randctrl_s42`** | 60.82 | 52.08 | 70.51 | 66.64 | **62.51** | 50.32 | 11.28 |
| **Ours-2: `wd_11_matched_b8_k1_s42`** | 59.89 | 51.91 | 70.13 | 63.82 | **61.44** | 50.16 | 11.20 |

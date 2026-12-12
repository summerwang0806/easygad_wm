# 50-Model Cross-Architecture Black-Box Audit Summary (Zero Pseudoreplication)

- **Generated (UTC)**: `2026-12-11T19:04:15.495106+00:00`
- **Protocol**: 1 independent student model = 1 sample (full-param fp32 global-token-mean SFT, 200-key WM-Basin bank, 2,000 responses/model)
- **Clean Negative Models (`clean`)**: `N = 11` (used for cross-model AUROC & FPR verification)

## 1. Table 2 & Table 4 — WM-Basin Cross-Model Black-Box Detection

| Method | N | `TPR@1%` ↓ | `TPR@5%` ↓ | `TPR@10%` ↓ | `AUROC` (→0.50) | `Med Rank/200` | `Med p` | `Mean z ± std` | `Mean S(k*)` | `Tokens (M)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 11 | 0.0% | 0.0% | 0.0% | — | 86.0/200 | 0.430 | +0.18 ± 0.42 | +0.1711 | 0.42 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 11 | 90.9% | 100.0% | 100.0% | 1.000 | 1.0/200 | 0.005 | +2.94 ± 0.43 | +0.2957 | 0.43 |
| **UP (DIPPER Paraphrase)** (`up`) | 11 | 0.0% | 0.0% | 0.0% | 0.967 | 33.0/200 | 0.165 | +0.90 ± 0.06 | +0.0102 | 0.21 |
| **TP (Targeted Paraphrase)** (`tp`) | 11 | 0.0% | 0.0% | 0.0% | 0.000 | 174.0/200 | 0.870 | -1.15 ± 0.07 | -0.0184 | 0.34 |

## 2. Table 2 & Table 6 — Sander '24 Corpus-Filtered Cross-Model Detection

| Method | N | `TPR@10%` ↓ | `TPR@5%` ↓ | `TPR@1%` ↓ | `TPR@0.1%` ↓ | `Mean z ± std` | `Med -log10 p` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 11 | 0.0% | 0.0% | 0.0% | 0.0% | -0.14 ± 0.82 | 0.28 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 11 | 81.8% | 81.8% | 72.7% | 36.4% | +2.81 ± 1.29 | 2.75 |
| **UP (DIPPER Paraphrase)** (`up`) | 11 | 0.0% | 0.0% | 0.0% | 0.0% | -0.16 ± 0.84 | 0.21 |
| **TP (Targeted Paraphrase)** (`tp`) | 11 | 0.0% | 0.0% | 0.0% | 0.0% | +0.29 ± 0.45 | 0.39 |

## 3. Table 2 & Table 7 — Open-Weight Cross-Model Detection (`orig. 512` & `train 512`)

| Method | N | `orig` TPR@5% ↓ | `orig` TPR@1% ↓ | `orig` TPR@0.1% ↓ | `orig` Mean $z$ | `train` TPR@5% ↓ | `train` TPR@1% ↓ | `train` TPR@0.1% ↓ | `train` Mean $z$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 11 | 9.1% | 0.0% | 0.0% | +0.78 | 0.0% | 0.0% | 0.0% | +0.01 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 11 | 90.9% | 90.9% | 90.9% | +4.53 | 90.9% | 90.9% | 90.9% | +6.23 |
| **UP (DIPPER Paraphrase)** (`up`) | 11 | 90.9% | 27.3% | 0.0% | +1.97 | 81.8% | 36.4% | 0.0% | +2.10 |
| **TP (Targeted Paraphrase)** (`tp`) | 11 | 9.1% | 9.1% | 0.0% | +0.95 | 36.4% | 0.0% | 0.0% | +1.41 |

## 4. Per-Architecture Family Breakdown (Cross-Family Generalization)

| Method | Family | N | WM `TPR@5%` ↓ | WM `Med Rank/200` | WM `Mean z` | Sander `TPR@5%` ↓ | Sander `Mean z` |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean` | Llama | 3 | 0.0% | 136.0/200 | -0.35 | 0.0% | -0.49 |
| `clean` | Qwen2.5 | 4 | 0.0% | 60.0/200 | +0.55 | 0.0% | -0.44 |
| `clean` | Qwen3 | 4 | 0.0% | 90.0/200 | +0.20 | 0.0% | +0.44 |
| `vanilla` | Llama | 3 | 100.0% | 1.0/200 | +2.47 | 100.0% | +3.28 |
| `vanilla` | Qwen2.5 | 4 | 100.0% | 1.0/200 | +3.33 | 75.0% | +2.76 |
| `vanilla` | Qwen3 | 4 | 100.0% | 1.0/200 | +2.89 | 75.0% | +2.52 |
| `up` | Llama | 3 | 0.0% | 33.0/200 | +0.90 | 0.0% | +0.10 |
| `up` | Qwen2.5 | 4 | 0.0% | 33.0/200 | +0.93 | 0.0% | -0.60 |
| `up` | Qwen3 | 4 | 0.0% | 36.0/200 | +0.86 | 0.0% | +0.08 |
| `tp` | Llama | 3 | 0.0% | 172.0/200 | -1.13 | 0.0% | +0.51 |
| `tp` | Qwen2.5 | 4 | 0.0% | 175.0/200 | -1.17 | 0.0% | +0.28 |
| `tp` | Qwen3 | 4 | 0.0% | 172.0/200 | -1.14 | 0.0% | +0.14 |

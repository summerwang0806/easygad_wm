# 50-Model Cross-Architecture Black-Box Audit Summary (Zero Pseudoreplication)

- **Generated (UTC)**: `2026-12-16T03:10:23.748363+00:00`
- **Protocol**: 1 independent student model = 1 sample (full-param fp32 global-token-mean SFT, 200-key WM-Basin bank, 2,000 responses/model)
- **Clean Negative Models (`clean`)**: `N = 50` (used for cross-model AUROC & FPR verification)

## 1. Table 2 & Table 4 — WM-Basin Cross-Model Black-Box Detection

| Method | N | `TPR@1%` ↓ | `TPR@5%` ↓ | `TPR@10%` ↓ | `AUROC` (→0.50) | `Med Rank/200` | `Med p` | `Mean z ± std` | `Mean S(k*)` | `Tokens (M)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 50 | 0.0% | 0.0% | 2.0% | — | 79.0/200 | 0.395 | +0.18 ± 0.52 | +0.1759 | 0.43 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 50 | 94.0% | 96.0% | 100.0% | 1.000 | 1.0/200 | 0.005 | +3.04 ± 0.56 | +0.3079 | 0.43 |
| **UP (DIPPER Paraphrase)** (`up`) | 50 | 0.0% | 0.0% | 0.0% | 0.914 | 37.5/200 | 0.188 | +0.86 ± 0.09 | +0.0164 | 0.22 |
| **TP (Targeted Paraphrase)** (`tp`) | 50 | 0.0% | 0.0% | 0.0% | 0.014 | 176.0/200 | 0.880 | -1.19 ± 0.10 | -0.0135 | 0.33 |
| **Label Smoothing (eps=0.1)** (`ls`) | 50 | 12.0% | 44.0% | 66.0% | 0.983 | 14.0/200 | 0.070 | +1.66 ± 0.58 | +0.0160 | 0.65 |

## 2. Table 2 & Table 6 — Sander '24 Corpus-Filtered Cross-Model Detection

| Method | N | `TPR@10%` ↓ | `TPR@5%` ↓ | `TPR@1%` ↓ | `TPR@0.1%` ↓ | `Mean z ± std` | `Med -log10 p` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 50 | 2.0% | 0.0% | 0.0% | 0.0% | -0.23 ± 0.75 | 0.21 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 50 | 86.0% | 82.0% | 66.0% | 44.0% | +2.91 ± 1.38 | 2.76 |
| **UP (DIPPER Paraphrase)** (`up`) | 50 | 8.0% | 6.0% | 0.0% | 0.0% | +0.23 ± 0.82 | 0.44 |
| **TP (Targeted Paraphrase)** (`tp`) | 50 | 14.0% | 4.0% | 0.0% | 0.0% | +0.32 ± 0.77 | 0.41 |
| **Label Smoothing (eps=0.1)** (`ls`) | 50 | 50.0% | 36.0% | 20.0% | 8.0% | +1.54 ± 1.41 | 0.98 |

## 3. Table 2 & Table 7 — Open-Weight Cross-Model Detection (`orig. 512` & `train 512`)

| Method | N | `orig` TPR@5% ↓ | `orig` TPR@1% ↓ | `orig` TPR@0.1% ↓ | `orig` Mean $z$ | `train` TPR@5% ↓ | `train` TPR@1% ↓ | `train` TPR@0.1% ↓ | `train` Mean $z$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 50 | 6.0% | 0.0% | 0.0% | +0.68 | 0.0% | 0.0% | 0.0% | -0.09 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 50 | 94.0% | 94.0% | 94.0% | +5.06 | 94.0% | 94.0% | 94.0% | +7.52 |
| **UP (DIPPER Paraphrase)** (`up`) | 50 | 78.0% | 34.0% | 2.0% | +2.01 | 84.0% | 46.0% | 20.0% | +2.39 |
| **TP (Targeted Paraphrase)** (`tp`) | 50 | 16.0% | 2.0% | 0.0% | +1.03 | 46.0% | 16.0% | 8.0% | +1.78 |
| **Label Smoothing (eps=0.1)** (`ls`) | 50 | 94.0% | 94.0% | 94.0% | +4.85 | 94.0% | 94.0% | 94.0% | +7.08 |

## 4. Per-Architecture Family Breakdown (Cross-Family Generalization)

| Method | Family | N | WM `TPR@5%` ↓ | WM `Med Rank/200` | WM `Mean z` | Sander `TPR@5%` ↓ | Sander `Mean z` |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean` | Gemma-2 | 3 | 0.0% | 104.0/200 | -0.02 | 0.0% | -0.16 |
| `clean` | Llama | 15 | 0.0% | 116.0/200 | -0.27 | 0.0% | -0.14 |
| `clean` | Pythia | 2 | 0.0% | 139.0/200 | -0.53 | 0.0% | +0.05 |
| `clean` | Qwen2.5 | 18 | 0.0% | 59.5/200 | +0.56 | 0.0% | -0.44 |
| `clean` | Qwen3 | 12 | 0.0% | 73.5/200 | +0.35 | 0.0% | -0.10 |
| `vanilla` | Gemma-2 | 3 | 100.0% | 1.0/200 | +2.90 | 100.0% | +5.37 |
| `vanilla` | Llama | 15 | 100.0% | 1.0/200 | +2.77 | 100.0% | +3.40 |
| `vanilla` | Pythia | 2 | 0.0% | 17.5/200 | +1.42 | 100.0% | +4.26 |
| `vanilla` | Qwen2.5 | 18 | 100.0% | 1.0/200 | +3.52 | 77.8% | +2.67 |
| `vanilla` | Qwen3 | 12 | 100.0% | 1.0/200 | +2.94 | 58.3% | +1.82 |
| `up` | Gemma-2 | 3 | 0.0% | 52.0/200 | +0.68 | 33.3% | +1.06 |
| `up` | Llama | 15 | 0.0% | 34.0/200 | +0.89 | 0.0% | +0.31 |
| `up` | Pythia | 2 | 0.0% | 35.5/200 | +0.88 | 0.0% | +0.15 |
| `up` | Qwen2.5 | 18 | 0.0% | 39.0/200 | +0.87 | 5.6% | +0.08 |
| `up` | Qwen3 | 12 | 0.0% | 38.0/200 | +0.83 | 8.3% | +0.18 |
| `tp` | Gemma-2 | 3 | 0.0% | 170.0/200 | -1.09 | 33.3% | +1.55 |
| `tp` | Llama | 15 | 0.0% | 176.0/200 | -1.19 | 0.0% | +0.12 |
| `tp` | Pythia | 2 | 0.0% | 174.5/200 | -1.18 | 0.0% | +0.17 |
| `tp` | Qwen2.5 | 18 | 0.0% | 177.5/200 | -1.24 | 5.6% | +0.36 |
| `tp` | Qwen3 | 12 | 0.0% | 174.5/200 | -1.16 | 0.0% | +0.23 |
| `ls` | Gemma-2 | 3 | 33.3% | 13.0/200 | +1.38 | 100.0% | +5.75 |
| `ls` | Llama | 15 | 40.0% | 14.0/200 | +1.70 | 40.0% | +1.45 |
| `ls` | Pythia | 2 | 0.0% | 22.5/200 | +1.16 | 100.0% | +2.68 |
| `ls` | Qwen2.5 | 18 | 66.7% | 7.0/200 | +1.86 | 27.8% | +1.09 |
| `ls` | Qwen3 | 12 | 25.0% | 21.5/200 | +1.45 | 16.7% | +1.10 |

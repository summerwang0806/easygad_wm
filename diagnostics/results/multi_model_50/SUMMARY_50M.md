# 50-Model Cross-Architecture Black-Box Audit Summary (Zero Pseudoreplication)

- **Generated (UTC)**: `2026-12-14T01:22:44.417046+00:00`
- **Protocol**: 1 independent student model = 1 sample (full-param fp32 global-token-mean SFT, 200-key WM-Basin bank, 2,000 responses/model)
- **Clean Negative Models (`clean`)**: `N = 45` (used for cross-model AUROC & FPR verification)

## 1. Table 2 & Table 4 — WM-Basin Cross-Model Black-Box Detection

| Method | N | `TPR@1%` ↓ | `TPR@5%` ↓ | `TPR@10%` ↓ | `AUROC` (→0.50) | `Med Rank/200` | `Med p` | `Mean z ± std` | `Mean S(k*)` | `Tokens (M)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 45 | 0.0% | 0.0% | 2.2% | — | 78.0/200 | 0.390 | +0.22 ± 0.52 | +0.1770 | 0.43 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 44 | 95.5% | 97.7% | 100.0% | 1.000 | 1.0/200 | 0.005 | +3.04 ± 0.53 | +0.3071 | 0.43 |
| **UP (DIPPER Paraphrase)** (`up`) | 44 | 0.0% | 0.0% | 0.0% | 0.903 | 38.0/200 | 0.190 | +0.86 ± 0.08 | +0.0155 | 0.22 |
| **TP (Targeted Paraphrase)** (`tp`) | 38 | 0.0% | 0.0% | 0.0% | 0.016 | 175.0/200 | 0.875 | -1.18 ± 0.09 | -0.0163 | 0.33 |
| **Label Smoothing (eps=0.1)** (`ls`) | 18 | 5.6% | 66.7% | 72.2% | 0.982 | 6.0/200 | 0.030 | +1.82 ± 0.59 | -0.0065 | 0.69 |

## 2. Table 2 & Table 6 — Sander '24 Corpus-Filtered Cross-Model Detection

| Method | N | `TPR@10%` ↓ | `TPR@5%` ↓ | `TPR@1%` ↓ | `TPR@0.1%` ↓ | `Mean z ± std` | `Med -log10 p` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 45 | 2.2% | 0.0% | 0.0% | 0.0% | -0.25 ± 0.79 | 0.19 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 44 | 84.1% | 79.5% | 63.6% | 43.2% | +2.83 ± 1.40 | 2.68 |
| **UP (DIPPER Paraphrase)** (`up`) | 44 | 6.8% | 4.5% | 0.0% | 0.0% | +0.22 ± 0.80 | 0.43 |
| **TP (Targeted Paraphrase)** (`tp`) | 38 | 13.2% | 5.3% | 0.0% | 0.0% | +0.35 ± 0.75 | 0.41 |
| **Label Smoothing (eps=0.1)** (`ls`) | 18 | 27.8% | 16.7% | 0.0% | 0.0% | +0.92 ± 0.77 | 0.71 |

## 3. Table 2 & Table 7 — Open-Weight Cross-Model Detection (`orig. 512` & `train 512`)

| Method | N | `orig` TPR@5% ↓ | `orig` TPR@1% ↓ | `orig` TPR@0.1% ↓ | `orig` Mean $z$ | `train` TPR@5% ↓ | `train` TPR@1% ↓ | `train` TPR@0.1% ↓ | `train` Mean $z$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean-SFT (Negative Control)** (`clean`) | 45 | 6.7% | 0.0% | 0.0% | +0.68 | 0.0% | 0.0% | 0.0% | -0.09 |
| **Vanilla / SeqKD SFT (Unmitigated)** (`vanilla`) | 44 | 93.2% | 93.2% | 93.2% | +4.93 | 93.2% | 93.2% | 93.2% | +7.21 |
| **UP (DIPPER Paraphrase)** (`up`) | 44 | 77.3% | 31.8% | 2.3% | +1.98 | 81.8% | 45.5% | 18.2% | +2.33 |
| **TP (Targeted Paraphrase)** (`tp`) | 38 | 13.2% | 2.6% | 0.0% | +0.96 | 39.5% | 5.3% | 2.6% | +1.58 |
| **Label Smoothing (eps=0.1)** (`ls`) | 18 | 100.0% | 100.0% | 100.0% | +4.94 | 100.0% | 100.0% | 100.0% | +6.12 |

## 4. Per-Architecture Family Breakdown (Cross-Family Generalization)

| Method | Family | N | WM `TPR@5%` ↓ | WM `Med Rank/200` | WM `Mean z` | Sander `TPR@5%` ↓ | Sander `Mean z` |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean` | Gemma-2 | 2 | 0.0% | 100.5/200 | -0.02 | 0.0% | -0.20 |
| `clean` | Llama | 13 | 0.0% | 116.0/200 | -0.29 | 0.0% | -0.15 |
| `clean` | Pythia | 1 | 0.0% | 139.0/200 | -0.58 | 0.0% | +0.44 |
| `clean` | Qwen2.5 | 17 | 0.0% | 59.0/200 | +0.60 | 0.0% | -0.48 |
| `clean` | Qwen3 | 12 | 0.0% | 73.5/200 | +0.35 | 0.0% | -0.10 |
| `vanilla` | Gemma-2 | 2 | 100.0% | 1.0/200 | +2.83 | 100.0% | +5.50 |
| `vanilla` | Llama | 13 | 100.0% | 1.0/200 | +2.72 | 100.0% | +3.44 |
| `vanilla` | Pythia | 1 | 0.0% | 18.0/200 | +1.44 | 100.0% | +3.95 |
| `vanilla` | Qwen2.5 | 16 | 100.0% | 1.0/200 | +3.52 | 75.0% | +2.68 |
| `vanilla` | Qwen3 | 12 | 100.0% | 1.0/200 | +2.94 | 58.3% | +1.82 |
| `up` | Gemma-2 | 2 | 0.0% | 52.5/200 | +0.68 | 0.0% | +0.73 |
| `up` | Llama | 13 | 0.0% | 34.0/200 | +0.90 | 0.0% | +0.24 |
| `up` | Pythia | 1 | 0.0% | 41.0/200 | +0.81 | 0.0% | +1.21 |
| `up` | Qwen2.5 | 16 | 0.0% | 40.5/200 | +0.87 | 6.2% | +0.12 |
| `up` | Qwen3 | 12 | 0.0% | 38.0/200 | +0.83 | 8.3% | +0.18 |
| `tp` | Gemma-2 | 1 | 0.0% | 176.0/200 | -1.18 | 100.0% | +1.88 |
| `tp` | Llama | 11 | 0.0% | 174.0/200 | -1.16 | 0.0% | +0.15 |
| `tp` | Qwen2.5 | 14 | 0.0% | 176.5/200 | -1.22 | 7.1% | +0.50 |
| `tp` | Qwen3 | 12 | 0.0% | 174.5/200 | -1.16 | 0.0% | +0.23 |
| `ls` | Llama | 2 | 50.0% | 21.0/200 | +1.67 | 50.0% | +1.37 |
| `ls` | Qwen2.5 | 8 | 100.0% | 5.5/200 | +2.14 | 12.5% | +0.69 |
| `ls` | Qwen3 | 8 | 37.5% | 21.0/200 | +1.53 | 12.5% | +1.04 |

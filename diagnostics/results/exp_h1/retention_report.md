# Experiment H1: Local (prev n-gram, token) Retention & KGW Greenlist Decomposition

- **Generated (UTC)**: `2026-12-07T03:06:55.396925+00:00`
- **Original KGW Teacher Parquet**: `data/dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet`
- **KGW Evaluation Key (Eval Only)**: `k*=15485863`, `gamma=0.5`
- **Note**: Stratification uses ONLY the key-free `n=1` retention rate; `k*` is never used to filter or alter training data.

## 1. (prev n-gram, token) Retention Rate by Dataset (`n = 1, 2, 3`)

| Dataset | Rows | `n=1` Corpus Ret. | `n=1` Sample `mean±std` | `n=2` Corpus Ret. | `n=3` Corpus Ret. |
|---|---:|---:|---:|---:|---:|
| `up_dipper` | 14,511 | `37.05%` | `38.82±16.08%` | `21.57%` | `14.08%` |
| `tp_student` | 14,511 | `51.80%` | `49.66±24.12%` | `40.92%` | `34.51%` |

## 2. KGW Greenlist Hit Rate Decomposition (`n=1`: Retained Pairs vs Modified Pairs)

| Dataset | Retained Green % (raw) | Retained $z$ (dedup) | Modified Green % (raw) | Modified $z$ (dedup) | All Green % (raw) | All $z$ (dedup) |
|---|---:|---:|---:|---:|---:|---:|
| `up_dipper` | `63.26%` | `+112.43` (`-log10p=2747.25`) | `47.06%` | `-15.09` (`-log10p=0.00`) | `53.06%` | `+35.99` (`-log10p=283.28`) |
| `tp_student` | `63.19%` | `+188.14` (`-log10p=7688.64`) | `41.91%` | `-18.58` (`-log10p=0.00`) | `52.93%` | `+116.81` (`-log10p=2965.25`) |

## 3. Key-Free Tertile Stratification (`n=1` Retention Rate)

| Dataset | Stratum | Rows | `n=1` Retention Range | `n=1` Mean ± Std | Mean Tokens | Parquet |
|---|---|---:|---:|---:|---:|---|
| `up_dipper` | `low` | 4,837 | `0.0%–31.9%` | `22.31±7.87%` | `132.3` | `diagnostics/data/h1_strata/up_dipper_low_train.parquet` |
| `up_dipper` | `mid` | 4,837 | `31.9%–44.2%` | `37.90±3.50%` | `149.9` | `diagnostics/data/h1_strata/up_dipper_mid_train.parquet` |
| `up_dipper` | `high` | 4,837 | `44.2%–100.0%` | `56.25±11.15%` | `104.1` | `diagnostics/data/h1_strata/up_dipper_high_train.parquet` |


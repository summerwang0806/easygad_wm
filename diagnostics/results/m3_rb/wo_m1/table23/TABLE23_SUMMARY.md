# Table 25/23 Complete Fill Summary (`M2 + M3 w/o M1`, Dolly-15k, KGW n=1,2,3, seed 42)

- Updated (UTC): `2026-12-31T12:16:51.784396+00:00`
- Progress: **15 / 16** Stage-2 tasks complete
- Pending: mt_bench_judge:RB_wo_M1_n1_s42_dolly

## 1. Ready-to-Fill Table 25/23 Rows (Exact Column Order)

| Method / Panel | Eff. Cov. | BB Full z | BB Sander z | OW orig z | OW orig TPR@5% | OW train z | ROUGE-L (14B) | Sev. Rep. | Clean NLL (Full / Q1) | 5-Task Avg | SQuAD EM | SQuAD F1 | MT-Bench | Win vs. Clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| n=1 `RB_wo_M1` | 55.59% | +0.01 | -0.01 | +0.25 | 1.6% | +2.14 | 0.266 | 10.6% | 1.2664 / 0.9610 | 59.17 | 4.18 | 29.90 | -- | 47.45% |
| n=2 `RB_wo_M1` | 13.45% | -0.31 | -1.22 | +1.04 | 8.1% | +1.64 | 0.266 | 8.0% | 1.2815 / 0.9760 | 58.99 | 3.84 | 30.78 | 3.79 | 47.45% |
| n=3 `RB_wo_M1` | 3.58% | +1.82 | +1.64 | +2.46 | 9.7% | -0.18 | 0.259 | 20.8% | 1.2899 / 1.0048 | 58.52 | 3.18 | 30.21 | 3.56 | 45.35% |


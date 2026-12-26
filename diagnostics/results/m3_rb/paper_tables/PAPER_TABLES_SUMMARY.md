# Final Paper Tables Fill Summary (`A_gain` M1+M2 & `RB_cross` M1+M2+M3, seed 42)

- Updated (UTC): `2026-12-26T01:52:10.643328+00:00`
- Progress: **24 / 30** tasks complete
- Pending: mt_bench_judge:A_gain_n1_s42_dolly, mt_bench_judge:RB_cross_n1_s42_dolly, mt_bench_judge:A_gain_n2_s42_dolly, mt_bench_judge:RB_cross_n2_s42_dolly, mt_bench_judge:A_gain_n3_s42_dolly, mt_bench_judge:RB_cross_n3_s42_dolly

## 1. Table 23 Fill Slots (`SQuAD 1.1`, `MT-Bench`, `Win vs. Clean`, `n=1 OW orig.`)

| Model | n | SQuAD EM ↑ | SQuAD F1 ↑ | MT-Bench ↑ | Win vs. Clean ↑ | Legacy OW orig z / TPR@5% |
|---|---:|---:|---:|---:|---:|---|
| `A_gain_n1_s42_dolly` | 1 | 4.82 | 30.55 | -- | 47.25% | +1.08 / 1.6% |
| `RB_cross_n1_s42_dolly` | 1 | 3.60 | 29.68 | -- | 49.80% | +0.60 / 0.0% |
| `A_gain_n2_s42_dolly` | 2 | 6.02 | 33.09 | -- | 48.20% | -- |
| `RB_cross_n2_s42_dolly` | 2 | 8.49 | 33.46 | -- | 48.15% | -- |
| `A_gain_n3_s42_dolly` | 3 | 11.87 | 36.95 | -- | 44.40% | -- |
| `RB_cross_n3_s42_dolly` | 3 | 8.36 | 34.64 | -- | 49.00% | -- |

## 2. Table 14 / 20 (`n=1` Dolly-500 Text Quality & LLM-Judge)

| Model | ROUGE 14B | ROUGE Hum | SeqRep3 Mean | SevRep % | EOS End % | Llama3 PPL | Full / Q1 NLL | Win vs. Clean |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `A_gain_n1_s42_dolly` | 0.303 | 0.215 | 0.106 | 8.40% | 0.0% | -- | 1.2641 / 0.9598 | 47.25% |
| `RB_cross_n1_s42_dolly` | 0.303 | 0.211 | 0.094 | 7.00% | 0.0% | -- | 1.2629 / 0.9532 | 49.80% |

## 3. Table 15 / 21 (`n=1` General Downstream Capabilities)

| Model | MT-Bench | ARC-Easy | HellaSwag | PIQA | BoolQ | Avg-4 | SQuAD EM / F1 | LAMBADA Acc / PPL |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `A_gain_n1_s42_dolly` | -- | 60.52 | 51.83 | 70.18 | 63.55 | 61.52 | 4.82 / 30.55 | 49.87 / 11.40 |
| `RB_cross_n1_s42_dolly` | -- | 60.06 | 51.87 | 70.62 | 64.10 | 61.66 | 3.60 / 29.68 | 49.78 / 11.55 |

## 4. Tables 1-6 (`n=1` Unified Three-Paradigm Detection)

| Model | WM-Basin TPR@10/5/1% & AUROC | Sander TPR@5/1% | OW orig TPR@5/1% / z / -log10p |
|---|---|---|---|
| `A_gain_n1_s42_dolly` | 12.0% / 1.0% / 0.0% (AUROC 0.988) | 1.0% / 0.0% | 1.6% / 0.0% / +1.08 / 0.86 |
| `RB_cross_n1_s42_dolly` | 13.0% / 0.0% / 0.0% (AUROC 0.991) | 0.0% / 0.0% | 0.0% / 0.0% / +0.60 / 0.56 |


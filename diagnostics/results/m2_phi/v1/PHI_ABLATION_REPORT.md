# Module 2 Margin-Loss Ablation: Varying phi(Delta) on the Pairwise Difference

- Generated (UTC): `2026-12-31T11:03:12.582063+00:00`
- Protocol: exact same M1 (`gain`, `B=16`, `P=256` at `n=1`) + M3 (`rb_cross` complete pair graph + degree weighting) + stopping loss (`stop_weight=1.0`), `Qwen2.5-0.5B`, KGW (`gamma=0.5, delta=3.0`), seed `42`.
- Baseline `RB_cross (Logistic)` loaded read-only from `diagnostics/results/m3_rb/v1/jobs`.

## 1. Dolly Results (Detection & Instruction-Following Utility)

| Method | phi(Delta) | n | Train (s) | Grad Norm | BB Full / Sander z | OW train z | 5-Task Avg ↑ | 4-Task Avg ↑ | Clean NLL ↓ | Q1 NLL ↓ | Sev. Rep. ↓ | ROUGE-L ↑ |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| RB_cross (Logistic, Ours) | `log(1 + exp(-Delta))` | 1 | 1326.1 | 1.463 | -1.31 / -1.39 | +1.37 | 59.29 | 61.66 | 1.2629 | 0.9532 | 6.2% | 0.2694 |
| Phi_sigmoid | `2 * sigmoid(-Delta)` | 1 | 1484.6 | 1.469 | +0.83 / +0.77 | +0.89 | 59.51 | 61.22 | 1.4193 | 1.0604 | 13.4% | 0.2794 |
| Phi_hinge_m1 | `max(0, 1 - Delta)` | 1 | 1389.0 | 1.646 | +0.63 / +0.64 | +1.69 | 57.72 | 60.61 | 1.3547 | 1.0263 | 4.2% | 0.2403 |
| Phi_hinge_m4 | `max(0, 4 - Delta)` | 1 | 1368.0 | 3.410 | -1.15 / -1.20 | +1.26 | 59.73 | 61.29 | 1.4455 | 1.0871 | 12.4% | 0.2835 |
| Phi_probit | `-log Phi(Delta)` | 1 | 1338.5 | 1.823 | -0.51 / -0.46 | +1.41 | 56.95 | 60.30 | 1.4594 | 1.1191 | 3.6% | 0.2330 |

## 2. Math CoT Results (Detection & Multi-Step Reasoning Accuracy)

| Method | phi(Delta) | n | Train (s) | Grad Norm | BB Full / Sander z | OW orig / train z | 5-Acc Avg ↑ | Chat GSM / SVAMP | Comp GSM / SVAMP / M500 | Math NLL ↓ | Math Rep. ↓ |
|---|---|---:|---:|---:|---|---|---:|---|---|---:|---:|
| RB_cross (Logistic, Ours) | `log(1 + exp(-Delta))` | 1 | 1272.5 | 0.393 | -0.82 / -1.02 | +3.79 / +3.35 | 43.91 | 41.55 / 55.00 | 42.61 / 58.20 / 22.20 | 0.3054 | 25.8% |
| Phi_sigmoid | `2 * sigmoid(-Delta)` | 1 | 1752.4 | 0.431 | -0.69 / -0.86 | +3.43 / +2.52 | 43.47 | 40.03 / 56.50 | 42.30 / 59.50 / 19.00 | 0.4346 | 24.2% |
| Phi_hinge_m1 | `max(0, 1 - Delta)` | 1 | 1460.0 | 0.459 | -0.52 / -0.84 | +3.98 / +3.18 | 44.52 | 41.55 / 56.90 | 42.46 / 59.50 / 22.20 | 0.3257 | 26.4% |
| Phi_hinge_m4 | `max(0, 4 - Delta)` | 1 | 1493.9 | 1.444 | -1.54 / -1.61 | +3.90 / +2.58 | 43.74 | 42.15 / 56.40 | 43.14 / 57.80 / 19.20 | 0.3952 | 25.6% |
| Phi_probit | `-log Phi(Delta)` | 1 | 1509.2 | 0.471 | +0.41 / +0.16 | +4.03 / +3.09 | 42.86 | 39.88 / 56.00 | 40.11 / 57.70 / 20.60 | 0.3450 | 25.0% |

## 3. Paper-Protocol White-Box Geometry & Legacy Open-Weight (Dolly n=1, `--with-basin-eval`)

| Method | phi(Delta) | OW orig z / -log10p | OW train z / -log10p | Along w | Along/Total | WM Width | Center z | Basin Max 2D | ROUGE-L (14B) | Sev. Rep. |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RB_cross (Logistic, Ours) | `log(1 + exp(-Delta))` | +0.60 / 0.56 | +1.63 / 1.28 | -0.98 | 72.0% | 0.00 | +0.25 | 13.40 | 0.303 | 7.0% |
| Phi_sigmoid | `2 * sigmoid(-Delta)` | +0.76 / 0.65 | +1.66 / 1.32 | -0.98 | 70.5% | 0.00 | +0.63 | 11.46 | 0.318 | 12.0% |
| Phi_hinge_m1 | `max(0, 1 - Delta)` | +0.87 / 0.72 | +1.30 / 1.02 | -1.00 | 72.6% | 0.00 | +0.54 | 13.53 | 0.287 | 4.4% |
| Phi_hinge_m4 | `max(0, 4 - Delta)` | +0.35 / 0.44 | +2.06 / 1.71 | -0.97 | 69.9% | 0.00 | +0.57 | 15.55 | 0.318 | 13.4% |
| Phi_probit | `-log Phi(Delta)` | +0.88 / 0.72 | +1.77 / 1.42 | -1.00 | 72.6% | 0.00 | +1.06 | 12.16 | 0.264 | 2.2% |



# M3 Self-Iterating Search Leaderboard (Balanced Pair-Graph Supervision)

- **Updated (UTC)**: `2026-12-23T02:40:26.021137+00:00`
- **Total Evaluated Candidates**: `14`
- **Dolly n=1 Baseline (`M1+M2`)**: NLL `1.2642`, SevRep `5.6%`, ROUGE `0.273`, 5-Task `58.8`, LAMBADA `48.26`, SQuAD F1 `29.78`
- **Math n=1 Baseline (`M1+M2`)**: Chat GSM8K `37.6%`, Comp GSM8K `39.88%`, SVAMP `56.5/58.0%`, MATH-500 `19.2%`, NLL `0.3142`

| Rank | Round | Candidate | Dedupe / Deg / Pref | Gate | **Pareto ↑** | Dolly BB / OW_tr | Dolly NLL ↓ | Dolly Rep ↓ | Dolly 5T ↑ | Dolly LAMB ↑ | Math BB / OW_orig | Math Chat GSM8K ↑ | Math Comp GSM8K ↑ | Math-500 ↑ | Math NLL ↓ |
|---:|---:|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | R1 | `r1_canon_sinkhorn_ht_clip` | `canonical/sinkhorn/ht_clipped` | **PASS** | `+0.430` | `+0.03 / +0.72` | `1.2677` | `4.4%` | `59.38` | `49.85` | `-1.08 / +3.62 (3.2%)` | `39.12%` | `40.11%` | `22.00%` | `0.3060` |
| 2 | R3 | `r3_r1_canon_sinkhorn_ht_clip_lr_mix` | `canonical/sinkhorn/ht_clipped` | **PASS** | `+0.407` | `+0.07 / +0.88` | `1.2644` | `8.0%` | `59.32` | `50.11` | `-0.46 / +3.45 (1.6%)` | `40.33%` | `41.85%` | `21.60%` | `0.3081` |
| 3 | R3 | `r3_r1_canon_sinkhorn_ht_clip_lr_down` | `canonical/sinkhorn/ht_clipped` | **PASS** | `+0.388` | `+0.80 / +0.70` | `1.2629` | `7.0%` | `59.29` | `50.42` | `-1.35 / +3.53 (3.2%)` | `39.50%` | `42.46%` | `20.60%` | `0.3039` |
| 4 | R1 | `r1_canon_invsqrt` | `canonical/inv_sqrt/none` | **PASS** | `+0.388` | `+0.50 / +1.59` | `1.2635` | `7.0%` | `58.91` | `48.36` | `+0.14 / +3.79 (1.6%)` | `39.80%` | `42.38%` | `21.40%` | `0.3037` |
| 5 | R2 | `r2_from_r1_canon_sinkhorn_ht_clip_deg_inv_sqrt` | `canonical/inv_sqrt/ht_clipped` | **PASS** | `+0.304` | `-0.22 / +0.65` | `1.2674` | `5.6%` | `59.34` | `49.80` | `+0.70 / +3.38 (3.2%)` | `39.65%` | `41.62%` | `19.60%` | `0.3063` |
| 6 | R1 | `r1_canon_sinkhorn` | `canonical/sinkhorn/none` | **PASS** | `+0.297` | `+0.20 / +1.30` | `1.2641` | `6.0%` | `58.82` | `48.48` | `-0.45 / +3.75 (4.8%)` | `39.27%` | `43.44%` | `20.00%` | `0.3036` |
| 7 | R1 | `r1_canon_invmax` | `canonical/inv_max/none` | **PASS** | `+0.287` | `+0.39 / +1.40` | `1.2633` | `7.6%` | `58.81` | `48.61` | `+0.07 / +3.79 (1.6%)` | `40.94%` | `42.46%` | `20.20%` | `0.3041` |
| 8 | R1 | `r1_canon_invsqrt_auto_kl` | `canonical/inv_sqrt/auto_kl_df` | **PASS** | `+0.257` | `-0.72 / +0.92` | `1.2660` | `6.4%` | `59.04` | `49.19` | `-0.69 / +3.59 (3.2%)` | `39.50%` | `41.93%` | `20.00%` | `0.3054` |
| 9 | R1 | `r1_canon_sinkhorn_auto_kl` | `canonical/sinkhorn/auto_kl_df` | **PASS** | `+0.241` | `-0.06 / +1.11` | `1.2659` | `8.8%` | `58.90` | `49.10` | `-0.16 / +3.41 (3.2%)` | `39.58%` | `42.15%` | `21.20%` | `0.3053` |
| 10 | R3 | `r3_r1_canon_sinkhorn_ht_clip_lr_up` | `canonical/sinkhorn/ht_clipped` | **PASS** | `+0.206` | `-0.48 / +0.47` | `1.2749` | `6.2%` | `59.50` | `49.43` | `-0.05 / +3.64 (3.2%)` | `38.67%` | `40.64%` | `20.40%` | `0.3121` |
| 11 | R2 | `r2_from_r1_canon_sinkhorn_ht_clip_ded_distinct` | `distinct/sinkhorn/ht_clipped` | **PASS** | `+0.156` | `+0.67 / +0.68` | `1.2675` | `7.0%` | `59.33` | `49.78` | `+0.35 / +3.40 (1.6%)` | `39.27%` | `41.77%` | `18.40%` | `0.3066` |
| 12 | R3 | `r3_r1_canon_invsqrt_lr_up` | `canonical/inv_sqrt/none` | **PASS** | `+0.147` | `+1.41 / +1.17` | `1.2700` | `5.2%` | `58.61` | `47.33` | `+0.52 / +3.69 (3.2%)` | `41.24%` | `41.55%` | `19.40%` | `0.3097` |
| 13 | R2 | `r2_from_r1_canon_sinkhorn_ht_clip_k_compact` | `canonical/sinkhorn/ht_clipped` | **PASS** | `-0.009` | `+0.94 / +0.75` | `1.2676` | `6.2%` | `59.42` | `50.13` | `-0.55 / +3.72 (8.1%)` | `40.33%` | `39.80%` | `20.00%` | `0.3241` |
| 14 | R1 | `r1_canon_sinkhorn_ht_sqrt` | `canonical/sinkhorn/ht_sqrt` | **FAIL** | `+0.521` | `+1.68 / +1.16` | `1.2648` | `5.2%` | `58.96` | `48.77` | `+0.02 / +3.61 (3.2%)` | `41.09%` | `42.84%` | `21.20%` | `0.3047` |

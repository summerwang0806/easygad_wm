# M3-U Self-Iterating Search Leaderboard (Unmatched-Position Supervision: Track A vs Track B)

- **Updated (UTC)**: `2026-12-23T15:11:37.752504+00:00`
- **Total Evaluated Candidates**: `3`
- **Dolly n=1 Anchor (`M1+M2`)**: NLL `1.2642`, SevRep `5.6%`, ROUGE `0.273`, 5-Task `58.8`, LAMBADA `48.26`
- **Math n=1 Anchor (`M1+M2`)**: Chat GSM8K `38.59%`, Comp GSM8K `42.46%`, SVAMP `51.4/58.2%`, MATH-500 `21.0%`, NLL `0.306`

| Rank | Rd | Trk | Candidate | Unm Mode / K / W | Eff.Cov (D/M) | Gate | **Pareto ↑** | Dolly BB / OW_tr | Dolly NLL ↓ | Dolly Rep ↓ | Dolly 5T ↑ | Dolly LAMB ↑ | Math BB / OW_orig | Math Chat GSM8K ↑ | Math Comp GSM8K ↑ | Math-500 ↑ | Math NLL ↓ |
|---:|---:|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | R1 | `A` | `r1_A_pnce_base_k8` | `pnce_base/K8/w1.0` | `99.2%/98.8%` | **FAIL** | `+0.209` | `+1.10 / +1.59` | `1.2599` | `4.2%` | `59.49` | `52.44` | `+0.91 / +3.86 (11.3%)` | `37.91%` | `41.02%` | `18.80%` | `0.3138` |
| 2 | R1 | `A` | `r1_A_pnce_ema_k8` | `pnce_ema/K8/w1.0` | `99.2%/98.8%` | **FAIL** | `-2.402` | `+0.71 / +1.46` | `1.2630` | `5.2%` | `59.47` | `51.83` | `-0.36 / +4.03 (17.7%)` | `31.54%` | `37.60%` | `16.00%` | `0.5264` |
| 3 | R1 | `A` | `r1_A_pnce_ema_all_k8` | `pnce_ema/K8/w0.5` | `99.2%/98.8%` | **FAIL** | `-3.915` | `+0.08 / +1.72` | `1.4752` | `12.6%` | `61.67` | `59.27` | `-0.39 / +4.04 (32.3%)` | `30.33%` | `34.80%` | `17.60%` | `0.4533` |

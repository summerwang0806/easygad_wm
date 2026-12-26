# Wide-Radius Sharp Watermark Basin Summary (Chang et al. Fig. 3 Style)

- Axis mode: `own-axis` | Ref: `wd_d3f_01_vanilla` | Task ctrl: `clean_gad_control` | Unified `vmax = 55.38`

| Model | `R_2D / R_1D` | `Center z` | `Center -log10p` | `Raw Max 2D` | `Raw Max WM 1D` | `WM Width (p<=0.05)` | `Task Width (p<=0.05)` | `Task/WM Ratio` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `wd_d3f_01_vanilla` (Vanilla SFT (δ=3)) | `±75 / ±150` | +4.48 | 5.43 | 55.38 | 55.38 | 29.31 | 28.13 | 0.96x |
| `wd_11_matched_b8_k1_s42` (Matched Distill. (M1)) | `±75 / ±150` | +0.43 | 0.48 | 7.57 | 8.27 | 0.00 | 0.00 | — |
| `A_gain_n1_s42_dolly` (A_gain_n1_s42_dolly) | `±75 / ±150` | +0.77 | 0.66 | 9.54 | 8.54 | 0.00 | 0.00 | — |
| `RB_cross_n1_s42_dolly` (RB_cross_n1_s42_dolly) | `±75 / ±150` | +0.27 | 0.41 | 8.92 | 8.40 | 0.00 | 0.00 | — |
| `clean_warmup_control` (Clean-Warmup) | `±75 / ±150` | +0.25 | 0.40 | 10.58 | 8.54 | 0.00 | 0.00 | — |

# Wide-Radius Sharp Watermark Basin Summary (Chang et al. Fig. 3 Style)

- Axis mode: `own-axis` | Ref: `wd_d3f_01_vanilla` | Task ctrl: `clean_gad_control` | Unified `vmax = 55.38`

| Model | `R_2D / R_1D` | `Center z` | `Center -log10p` | `Raw Max 2D` | `Raw Max WM 1D` | `WM Width (p<=0.05)` | `Task Width (p<=0.05)` | `Task/WM Ratio` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `wd_d3f_01_vanilla` (Vanilla SFT (δ=3)) | `±75 / ±150` | +4.48 | 5.43 | 55.38 | 55.38 | 29.31 | 28.13 | 0.96x |
| `wd_11_matched_b16_k4_pool256_lr1.5e-6_s42` (wd_11_matched_b16_k4_pool256_lr1.5e-6_s42) | `±75 / ±150` | +0.51 | 0.52 | 10.55 | 8.32 | 0.00 | 0.00 | — |
| `clean_warmup_control` (Clean-Warmup) | `±75 / ±150` | +0.25 | 0.40 | 10.58 | 8.54 | 0.00 | 0.00 | — |

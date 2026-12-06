# Watermark Basin Weight-Space Geometry Summary (Figure 3 Reproduction)

| Group | Model | Center `-log10 p` | Center `z` | Max 2D `-log10 p` | WM Width ($p\le 0.05$) | Task Width ($p\le 0.05$) | `R_2D / R_1D` | Along $w$ ($L_2$) | Along Task ($L_2$) | Orth ($L_2$) | Plot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `delta3` | `kgw_delta3_gad` | **3.78** | `+3.59` | `34.56` | `11.97` | `20.00` | `8.42 / 11.23` | `+0.00` | `+0.00` | `0.00` | `basin_kgw_delta3_gad.png` |
| `delta3` | `kgw_delta3_warmup` | **6.26** | `+4.87` | `60.41` | `11.90` | `21.92` | `8.42 / 11.23` | `-0.56` | `-0.01` | `0.70` | `basin_kgw_delta3_warmup.png` |
| `delta3` | `up_dipper_delta3_warmup` | **1.43** | `+1.79` | `10.83` | `9.15` | `11.71` | `8.42 / 11.23` | `-1.19` | `-0.15` | `1.18` | `basin_up_dipper_delta3_warmup.png` |
| `delta3` | `up_dipper_delta3_gad` | **1.96** | `+2.30` | `10.93` | `4.81` | `6.36` | `8.42 / 11.23` | `-1.18` | `-0.15` | `1.48` | `basin_up_dipper_delta3_gad.png` |
| `delta3` | `tp_delta3_warmup` | **0.28** | `-0.05` | `11.71` | `0.00` | `0.00` | `8.42 / 11.23` | `-1.16` | `-0.15` | `1.04` | `basin_tp_delta3_warmup.png` |
| `delta3` | `tp_delta3_gad` | **0.51** | `+0.49` | `11.09` | `0.00` | `0.00` | `8.42 / 11.23` | `-1.16` | `-0.14` | `1.36` | `basin_tp_delta3_gad.png` |
| `delta3` | `wn_delta3_gad_s2.5` | **0.15** | `-0.56` | `14.06` | `0.00` | `0.00` | `8.42 / 11.23` | `+0.00` | `+0.00` | `0.00` | `basin_wn_delta3_gad_s2.5.png` |
| `delta3` | `bl_b4_a1.0_delta3_sft` | **2.41** | `+2.66` | `32.09` | `11.66` | `18.26` | `8.42 / 11.23` | `-0.97` | `-0.05` | `0.98` | `basin_bl_b4_a1.0_delta3_sft.png` |
| `delta3` | `bl_sira_p25_delta3_sft` | **4.69** | `+4.10` | `51.09` | `11.78` | `21.59` | `8.42 / 11.23` | `-0.87` | `-0.04` | `0.98` | `basin_bl_sira_p25_delta3_sft.png` |
| `delta3` | `bl_label_smoothing_eps0.1_delta3` | **4.11** | `+3.78` | `21.52` | `13.69` | `22.46*` | `8.42 / 11.23` | `-0.86` | `-0.00` | `4.53` | `basin_bl_label_smoothing_eps0.1_delta3.png` |
| `delta3` | `bl_npo_s200_b0.1_delta3_warmup` | **0.30** | `-0.01` | `10.14` | `0.00` | `0.00` | `8.42 / 11.23` | `-0.61` | `-0.06` | `1.32` | `basin_bl_npo_s200_b0.1_delta3_warmup.png` |
| `delta3` | `bl_prune_10pct_delta3_warmup` | **5.65** | `+4.59` | `24.40` | `15.62` | `21.82` | `8.42 / 11.23` | `-0.56` | `-0.01` | `7.77` | `basin_bl_prune_10pct_delta3_warmup.png` |
| `delta3` | `bl_prune_20pct_delta3_warmup` | **6.52** | `+4.99` | `11.23` | `22.46*` | `21.53` | `8.42 / 11.23` | `-0.56` | `-0.01` | `22.08` | `basin_bl_prune_20pct_delta3_warmup.png` |
| `delta3` | `clean_gad_control` | **0.61** | `+0.69` | `2.45` | `0.00` | `0.00` | `8.42 / 11.23` | `-1.40` | `+1.03` | `0.00` | `basin_clean_gad_control_on_delta3.png` |
| `delta3` | `base_qwen25_05b` | **0.57** | `+0.61` | `3.21` | `0.00` | `0.00` | `8.42 / 11.23` | `-1.40` | `-0.33` | `0.00` | `basin_base_qwen25_05b_on_delta3.png` |
| `warmup_debias` | `wd_d3f_01_vanilla` | **5.50** | `+4.51` | `59.83` | `11.84` | `22.46*` | `8.42 / 11.23` | `+0.00` | `+0.00` | `0.00` | `basin_wd_d3f_01_vanilla.png` |
| `warmup_debias` | `wd_r3_dual_conf_reg` | **0.71** | `+0.86` | `7.62` | `0.00` | `0.00` | `8.42 / 11.23` | `-0.89` | `-0.24` | `0.95` | `basin_wd_r3_dual_conf_reg.png` |
| `warmup_debias` | `wd_r3_abl_pure_conf_reg` | **0.63** | `+0.73` | `7.26` | `0.00` | `0.00` | `8.42 / 11.23` | `-0.85` | `-0.22` | `0.80` | `basin_wd_r3_abl_pure_conf_reg.png` |
| `warmup_debias` | `wd_r3_abl_no_bias_gate` | **1.02** | `+1.31` | `19.90` | `0.00` | `0.00` | `8.42 / 11.23` | `-0.85` | `-0.24` | `0.79` | `basin_wd_r3_abl_no_bias_gate.png` |
| `warmup_debias` | `wd_r3_abl_no_u_gate` | **0.31** | `+0.03` | `7.20` | `0.00` | `0.00` | `8.42 / 11.23` | `-1.00` | `-0.26` | `0.80` | `basin_wd_r3_abl_no_u_gate.png` |
| `warmup_debias` | `wd_r3_dual_adaptive_poe` | **1.39** | `+1.74` | `28.82` | `11.48` | `7.28` | `8.42 / 11.23` | `-0.59` | `-0.12` | `0.97` | `basin_wd_r3_dual_adaptive_poe.png` |
| `warmup_debias` | `clean_gad_control` | **0.61** | `+0.69` | `2.62` | `0.00` | `0.00` | `8.42 / 11.23` | `-1.12` | `+1.05` | `0.00` | `basin_clean_gad_control_on_warmup_debias.png` |
| `warmup_debias` | `base_qwen25_05b` | **0.57** | `+0.61` | `2.98` | `0.00` | `0.00` | `8.42 / 11.23` | `-1.12` | `-0.31` | `0.00` | `basin_base_qwen25_05b_on_warmup_debias.png` |

> `*` indicates the 1D slice stayed above $p \le 0.05$ across the entire scan interval (clamped at $2 \cdot R_{1D}$).

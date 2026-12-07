# Matched-Origin Weight-Space Displacement Summary (Aligned with Chang et al., Tab. 17)

> Every method is decomposed strictly relative to its **homologous undefended origin** and that origin's Eq. (1) watermark axis $\hat{\Delta}_{\text{wm}}$.
> `Along w` and `Escape %` are comparable **within each homologous group only**; for cross-pipeline comparison, use unified-radius `own-axis Max 2D` and `Open-Weight` detection.

## Group A: verl SFT & Post-Distillation (Ref = SeqKD / kgw_delta3_warmup)

- Reference: `kgw_delta3_warmup` (`||Delta_wm|| = 1.0899`, `||Delta_task|| = 1.3621`)

| Model | Role | Total (`||Delta||_2`) | Along $w$ | Along / Total (%) | Escape % (`-Along w / ||Delta_wm||`) | Along Task | Orth. $L_2$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | Reference: Base (0.5B) | `1.1365` | `-1.0899` | `95.9%` | `+100.0%` | `-0.3219` | `0.0000` |
| `clean_warmup_control` | Reference: Clean-Warmup | `1.2122` | `-0.9137` | `75.4%` | `+83.8%` | `+0.4560` | `0.6532` |
| `clean_gad_control` | Reference: Clean-GAD | `1.5066` | `-1.0899` | `72.3%` | `+100.0%` | `+1.0402` | `0.0000` |
| `kgw_delta3_warmup` | Origin: SeqKD (KGW-Warmup) | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |
| `up_dipper_delta3_warmup` | Before: UP (DIPPER, Warmup) | `1.4221` | `-0.7984` | `56.1%` | `+73.3%` | `-0.1382` | `1.1687` |
| `tp_delta3_warmup` | Before: TP (Warmup) | `1.2812` | `-0.7656` | `59.8%` | `+70.2%` | `-0.1350` | `1.0185` |
| `wn_delta3_warmup_s2.5` | After: WN (SFT, bare weights = SeqKD) | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |
| `bl_npo_s200_b0.1_delta3_warmup` | After: NPO (from SeqKD) | `1.1224` | `-0.0309` | `2.8%` | `+2.8%` | `-0.0459` | `1.1210` |
| `kgw_delta3_gad` | After: GAD RL alignment (from SeqKD) | `0.8957` | `-0.0089` | `1.0%` | `+0.8%` | `+0.0110` | `0.8956` |
| `bl_prune_10pct_delta3_warmup` | After: Unstructured Pruning 10% (from SeqKD) | `7.7402` | `-0.0002` | `0.0%` | `+0.0%` | `-0.0001` | `7.7402` |
| `bl_prune_20pct_delta3_warmup` | After: Unstructured Pruning 20% (from SeqKD) | `22.0669` | `-0.0004` | `0.0%` | `+0.0%` | `+0.0010` | `22.0669` |
| `bl_label_smoothing_eps0.1_delta3` | During: Label Smoothing (eps=0.1) [separate stack] | `4.5257` | `-0.3896` | `8.6%` | `n/a†` | `+0.0073` | `4.5089` |

## Group B: fp32 Warmup SFT Stack (Ref = Vanilla SFT / wd_d3f_01_vanilla)

- Reference: `wd_d3f_01_vanilla` (`||Delta_wm|| = 1.1228`, `||Delta_task|| = 1.3621`)

| Model | Role | Total (`||Delta||_2`) | Along $w$ | Along / Total (%) | Escape % (`-Along w / ||Delta_wm||`) | Along Task | Orth. $L_2$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | Reference: Base (0.5B) | `1.1655` | `-1.1228` | `96.3%` | `+100.0%` | `-0.3127` | `0.0003` |
| `clean_warmup_control` | Reference: Clean-Warmup | `1.2542` | `-0.9617` | `76.7%` | `+85.7%` | `+0.4653` | `0.6570` |
| `clean_gad_control` | Reference: Clean-GAD | `1.5369` | `-1.1228` | `73.1%` | `+100.0%` | `+1.0495` | `0.0002` |
| `wd_d3f_01_vanilla` | Origin: Vanilla SFT (fp32) | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |
| `bl_b4_a1.0_delta3_sft` | Before: B4 (fp32 SFT) | `0.9107` | `-0.4193` | `46.0%` | `+37.3%` | `-0.0293` | `0.8079` |
| `bl_sira_p25_delta3_sft` | Before: SIRA (fp32 SFT) | `0.7898` | `-0.2852` | `36.1%` | `+25.4%` | `-0.0178` | `0.7363` |
| `wd_r3_dual_conf_reg` | Ours (SFT): Dual ConfReg+Curv | `1.3280` | `-0.8922` | `67.2%` | `+79.5%` | `-0.2361` | `0.9549` |
| `wd_r3_abl_pure_conf_reg` | Abl: Pure ConfReg (no Curv) | `1.1893` | `-0.8550` | `71.9%` | `+76.1%` | `-0.2171` | `0.7977` |
| `wd_r3_abl_no_bias_gate` | Abl: No Bias Gate (u_t only) | `1.1870` | `-0.8513` | `71.7%` | `+75.8%` | `-0.2353` | `0.7930` |
| `wd_r3_abl_no_u_gate` | Abl: Hard Bias Gate (no u_t) | `1.3064` | `-1.0021` | `76.7%` | `+89.3%` | `-0.2588` | `0.7971` |
| `wd_r3_dual_adaptive_poe` | Abl: Dual AdaptivePoE+Curv | `1.1477` | `-0.5949` | `51.8%` | `+53.0%` | `-0.1240` | `0.9736` |
| `bl_label_smoothing_eps0.1_delta3` | During: Label Smoothing (eps=0.1) [separate stack] | `4.4871` | `-0.2554` | `5.7%` | `n/a†` | `+0.0166` | `4.4798` |

## Group C: verl GAD Variants (Ref = KGW-GAD / kgw_delta3_gad)

- Reference: `kgw_delta3_gad` (`||Delta_wm|| = 1.4038`, `||Delta_task|| = 1.3621`)

| Model | Role | Total (`||Delta||_2`) | Along $w$ | Along / Total (%) | Escape % (`-Along w / ||Delta_wm||`) | Along Task | Orth. $L_2$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | Reference: Base (0.5B) | `1.4427` | `-1.4038` | `97.3%` | `+100.0%` | `-0.3330` | `0.0000` |
| `clean_warmup_control` | Reference: Clean-Warmup | `1.5047` | `-1.2748` | `84.7%` | `+90.8%` | `+0.4450` | `0.6641` |
| `clean_gad_control` | Reference: Clean-GAD | `1.7406` | `-1.4038` | `80.6%` | `+100.0%` | `+1.0292` | `0.0000` |
| `kgw_delta3_gad` | Origin: KGW-GAD | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |
| `up_dipper_delta3_gad` | UP (GAD) | `1.9001` | `-1.1830` | `62.3%` | `+84.3%` | `-0.1455` | `1.4798` |
| `tp_delta3_gad` | TP (GAD) | `1.7919` | `-1.1602` | `64.7%` | `+82.7%` | `-0.1447` | `1.3579` |
| `wn_delta3_gad_s2.5` | WN (GAD, bare weights = KGW-GAD) | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |


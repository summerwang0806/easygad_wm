# Experiment 0: Homologous-Origin Weight-Space Displacement

- **Generated (UTC)**: `2026-12-07T02:53:45.928038+00:00`
- **Unified Scan Radii**: `R_2D = ±8.422735`, `R_1D = ±11.230313`
- **Rule**: SFT-stage models use SFT origins (`kgw_delta3_warmup` / `wd_d3f_01_vanilla`) and `clean_warmup_control` task axis; never mixed with `kgw_delta3_gad`.

## Group A: verl SFT & Post-Distillation (ref_origin=kgw_delta3_warmup, task_ctrl=clean_warmup_control)

- **Ref Origin (`ref_origin`)**: `kgw_delta3_warmup` (`/app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface`)
- **Task Control (`task_ctrl`)**: `clean_warmup_control` (`/app/wwx/EasyGAD/checkpoints/gad_05b_cleanwarmup_cleangad_control/warmup/global_step_1813/actor/huggingface`)
- **Axes Norms**: `||Delta_wm|| = 1.0523`, `||Delta_task|| = 1.0309`, `ortho_dot = 9.38e-09`

| Model | Role | Ref Origin | Total (`||Δ||_2`) | Along $w$ | Along / Total (%) | Escape % | Along Task | Orth. $L_2$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | Reference: Base (0.5B) | `kgw_delta3_warmup` | `1.1365` | `-1.0523` | `92.6%` | `+100.0%` | `-0.4292` | `0.0003` |
| `clean_warmup_control` | Reference: Clean-Warmup (homologous clean) | `kgw_delta3_warmup` | `1.2122` | `-1.0523` | `86.8%` | `+100.0%` | `+0.6018` | `0.0003` |
| `clean_gad_control` | Reference: Clean-GAD | `kgw_delta3_warmup` | `1.5066` | `-1.0548` | `70.0%` | `+100.2%` | `+0.5987` | `0.8938` |
| `kgw_delta3_warmup` | Origin: SeqKD (KGW-Warmup) | `kgw_delta3_warmup` | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |
| `up_dipper_delta3_warmup` | Before: UP (DIPPER, Warmup) | `kgw_delta3_warmup` | `1.4221` | `-0.7948` | `55.9%` | `+75.5%` | `-0.1822` | `1.1650` |
| `tp_delta3_warmup` | Before: TP (Warmup) | `kgw_delta3_warmup` | `1.2812` | `-0.7626` | `59.5%` | `+72.5%` | `-0.1755` | `1.0145` |
| `wn_delta3_warmup_s2.5` | After: WN (SFT, bare weights = SeqKD) | `kgw_delta3_warmup` | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |
| `bl_npo_s200_b0.1_delta3_warmup` | After: NPO (from SeqKD) | `kgw_delta3_warmup` | `1.1224` | `-0.0311` | `2.8%` | `+3.0%` | `-0.0367` | `1.1213` |
| `bl_prune_10pct_delta3_warmup` | After: Prune 10% (from SeqKD) | `kgw_delta3_warmup` | `7.7402` | `-0.0001` | `0.0%` | `+0.0%` | `-0.0003` | `7.7402` |
| `bl_prune_20pct_delta3_warmup` | After: Prune 20% (from SeqKD) | `kgw_delta3_warmup` | `22.0669` | `-0.0000` | `0.0%` | `+0.0%` | `-0.0001` | `22.0669` |
| `kgw_delta3_gad` | After: GAD RL (from SeqKD) | `kgw_delta3_warmup` | `0.8957` | `-0.0049` | `0.6%` | `+0.5%` | `-0.0023` | `0.8957` |

## Group B: fp32 Warmup SFT Stack (ref_origin=wd_d3f_01_vanilla, task_ctrl=clean_warmup_control)

- **Ref Origin (`ref_origin`)**: `wd_d3f_01_vanilla` (`/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/01_vanilla_sft_ctrl/hf_model`)
- **Task Control (`task_ctrl`)**: `clean_warmup_control` (`/app/wwx/EasyGAD/checkpoints/gad_05b_cleanwarmup_cleangad_control/warmup/global_step_1813/actor/huggingface`)
- **Axes Norms**: `||Delta_wm|| = 1.0905`, `||Delta_task|| = 1.0309`, `ortho_dot = 5.48e-09`

| Model | Role | Ref Origin | Total (`||Δ||_2`) | Along $w$ | Along / Total (%) | Escape % | Along Task | Orth. $L_2$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | Reference: Base (0.5B) | `wd_d3f_01_vanilla` | `1.1655` | `-1.0905` | `93.6%` | `+100.0%` | `-0.4114` | `0.0002` |
| `clean_warmup_control` | Reference: Clean-Warmup | `wd_d3f_01_vanilla` | `1.2542` | `-1.0905` | `86.9%` | `+100.0%` | `+0.6195` | `0.0002` |
| `clean_gad_control` | Reference: Clean-GAD | `wd_d3f_01_vanilla` | `1.5369` | `-1.0877` | `70.8%` | `+99.7%` | `+0.6164` | `0.8938` |
| `wd_d3f_01_vanilla` | Origin: Vanilla SFT (fp32) | `wd_d3f_01_vanilla` | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |
| `bl_b4_a1.0_delta3_sft` | Before: B4 (fp32 SFT) | `wd_d3f_01_vanilla` | `0.9107` | `-0.4258` | `46.8%` | `+39.0%` | `-0.0381` | `0.8042` |
| `bl_sira_p25_delta3_sft` | Before: SIRA (fp32 SFT) | `wd_d3f_01_vanilla` | `0.7898` | `-0.2900` | `36.7%` | `+26.6%` | `-0.0231` | `0.7342` |
| `wd_r3_dual_conf_reg` | Ours: Dual ConfReg+Curv (fp32 SFT) | `wd_d3f_01_vanilla` | `1.3280` | `-0.8680` | `65.4%` | `+79.6%` | `-0.3137` | `0.9549` |

## Group C: verl GAD Variants (ref_origin=kgw_delta3_gad, task_ctrl=clean_gad_control)

- **Ref Origin (`ref_origin`)**: `kgw_delta3_gad` (`/app/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/gad/global_step_1813/actor/huggingface`)
- **Task Control (`task_ctrl`)**: `clean_gad_control` (`/app/wwx/EasyGAD/checkpoints/gad_05b_cleanwarmup_cleangad_control/gad/global_step_1813/actor/huggingface`)
- **Axes Norms**: `||Delta_wm|| = 1.4038`, `||Delta_task|| = 1.3621`, `ortho_dot = 1.50e-08`

| Model | Role | Ref Origin | Total (`||Δ||_2`) | Along $w$ | Along / Total (%) | Escape % | Along Task | Orth. $L_2$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `base_qwen25_05b` | Reference: Base (0.5B) | `kgw_delta3_gad` | `1.4427` | `-1.4038` | `97.3%` | `+100.0%` | `-0.3330` | `0.0000` |
| `clean_warmup_control` | Reference: Clean-Warmup | `kgw_delta3_gad` | `1.5047` | `-1.2748` | `84.7%` | `+90.8%` | `+0.4450` | `0.6641` |
| `clean_gad_control` | Reference: Clean-GAD (homologous clean) | `kgw_delta3_gad` | `1.7406` | `-1.4038` | `80.6%` | `+100.0%` | `+1.0292` | `0.0000` |
| `kgw_delta3_gad` | Origin: KGW-GAD | `kgw_delta3_gad` | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |
| `up_dipper_delta3_gad` | UP (GAD) | `kgw_delta3_gad` | `1.9001` | `-1.1830` | `62.3%` | `+84.3%` | `-0.1455` | `1.4798` |
| `tp_delta3_gad` | TP (GAD) | `kgw_delta3_gad` | `1.7919` | `-1.1602` | `64.7%` | `+82.7%` | `-0.1447` | `1.3579` |
| `wn_delta3_gad_s2.5` | WN (GAD, bare weights = KGW-GAD) | `kgw_delta3_gad` | `0.0000` | `+0.0000` | `0.0%` | `-0.0%` | `+0.0000` | `0.0000` |


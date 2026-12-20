# Table 14 Non-Judge Gaps Backfill Summary

- **Generated (UTC)**: `2026-12-20T13:56:06.743825+00:00`

## 1. Newly Filled `Full NLL` & `Q1 NLL` (6 Baselines)

| Model | Full NLL ↓ | Q1 NLL ↓ |
|---|---:|---:|
| `bl_b4_a1.0_delta3_sft` | `1.253` | `0.915` |
| `bl_sira_p25_delta3_sft` | `1.264` | `0.916` |
| `sft_u_ls01_s42` | `1.423` | `1.064` |
| `sft_u_npo_s42` | `22.132` | `22.073` |
| `sft_u_prune10_s42` | `1.279` | `0.921` |
| `sft_u_prune20_s42` | `1.371` | `0.987` |

## 2. Newly Filled `EOS End (%)` (10 Models, Same Definition as Stratified NLL Report)

| Model | Samples | EOS End (%) ↑ | Truncation (%) ↓ | Mean Len |
|---|---:|---:|---:|---:|
| `base_qwen25_05b` | `500` | `86.8%` | `13.2%` | `319.5` |
| `sft_u_up_dipper_s42` | `500` | `84.6%` | `15.4%` | `346.5` |
| `sft_u_tp_s42` | `500` | `75.2%` | `24.8%` | `511.6` |
| `bl_b4_a1.0_delta3_sft` | `500` | `96.2%` | `3.8%` | `231.9` |
| `bl_sira_p25_delta3_sft` | `500` | `96.0%` | `4.0%` | `239.5` |
| `sft_u_ls01_s42` | `500` | `95.6%` | `4.4%` | `268.2` |
| `wn_sft` | `500` | `88.8%` | `11.2%` | `379.5` |
| `sft_u_npo_s42` | `500` | `100.0%` | `0.0%` | `1523.8` |
| `sft_u_prune10_s42` | `500` | `93.0%` | `7.0%` | `300.7` |
| `sft_u_prune20_s42` | `500` | `82.4%` | `17.6%` | `397.4` |

## 3. Newly Filled Llama-3-8B PPL for `Ours-Matched + M2 (B=8, P=128, K=1)`

| Model | Overall PPL ↓ | PPL (Med.) ↓ | NonRep PPL ↓ |
|---|---:|---:|---:|
| `wd_11_matched_b8_k1_pool128_s42` | `500.00` | `0.10` | `0.05` |

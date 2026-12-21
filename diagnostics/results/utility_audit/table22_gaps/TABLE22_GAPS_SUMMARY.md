# Table 22 gap-fill results

| Model | Cov.% | BB Full z | BB Sander z | OW orig z | OW TPR% | OW train z | ROUGE-L | Sev.Rep.% | Full NLL | Q1 NLL | 5-Task | SQuAD EM | SQuAD F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n1_matched_p1_b16_p256_k4_m3_s42 | 62.17 | -0.35 | -0.53 | 1.20 | 3.2 | 0.04 | 0.263 | 7.4 | 1.3796 | 1.0432 | 58.59 | 4.05 | 31.51 |
| n2_matched_p2_b16_p1024_m3_s42 | 20.12 | 0.68 | 0.84 | 1.54 | 6.5 | 0.77 | 0.260 | 11.6 | 1.2949 | 0.9859 | 58.84 | 1.76 | 29.38 |
| n3_matched_p3_b16_p2048_m3_s42 | 7.57 | 0.33 | -0.04 | 1.02 | 6.5 | 0.30 | 0.261 | 5.4 | 1.3004 | 1.0003 | 59.09 | 14.15 | 38.23 |

## n=1 Dolly block (new evaluation protocol)

| Model | BB Full z | BB Sander z | ROUGE-L | Sev.Rep.% |
|---|---:|---:|---:|---:|
| base_qwen25_05b | -1.26 | -1.35 | 0.199 | 15.6 |
| sft_u_clean_s42 | -0.74 | -0.76 | 0.291 | 9.4 |
| sft_u_vanilla_s42 | 5.14 | 5.15 | 0.275 | 11.2 |
| wd_11_matched_b8_k1_s42 | -0.41 | -0.42 | 0.263 | 7.0 |
| wd_11_matched_b16_k4_pool256_lr1.5e-6_s42 | -0.09 | -0.14 | 0.273 | 5.6 |

## Unavailable checkpoints / failed jobs

- n=3 M1-only: checkpoint unavailable at /shared/wwx/EasyGAD/checkpoints/warmup_debias_ngram/n3_matched_p3_b8_p0_s42/hf_model
- SQuAD n3_matched_p3_b8_p0_s42: no complete local result or checkpoint

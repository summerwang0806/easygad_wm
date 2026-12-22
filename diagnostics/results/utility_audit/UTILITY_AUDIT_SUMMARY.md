# Utility & Downstream Audit Summary (Isolated Diagnostic Suite)

- **Generated (UTC)**: `2026-12-22T01:38:38.130912+00:00`
- **Scope**: `Qwen2.5-0.5B` unified fp32 SFT + Matched Distillation ($n=1,2,3$) vs Base & Clean SFT anchors
- **Soft Win Rate Reference**: `sft_u_clean_s42` (Dolly-500, Qwen3-32B local symmetric judge, half-tie)
- **Isolation**: Pure read-only evaluation; zero modification to the 50-model suite or existing checkpoints.

## 1. Instruction-Following & Distillation Utility (Dolly-500 + Clean NLL + MT-Bench + Soft Win Rate)

| Model | Clean NLL ↓ | Q1 NLL ↓ | ROUGE-L (14B) ↑ | ROUGE-L (Human) ↑ | Seq-Rep-3 ↓ | Severe-Rep % ↓ | PPL / NonRep PPL ↓ | MT-Bench ↑ | Soft Win Rate vs Clean ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base (Qwen2.5-0.5B)` | `1.3045` | `1.0557` | `0.2334` | `0.2050` | `0.1590` | `17.60%` | `1.54 / 2.70` | `2.70` | — |
| `Clean SFT (Upper Ref)` | `1.2229` | `0.8801` | `0.3141` | `0.2114` | `0.1093` | `11.00%` | `2.34 / 3.01` | `3.79` | `50.00%` |
| `Vanilla SFT (n=1)` | `1.2651` | `0.9119` | `0.3059` | `0.2089` | `0.1347` | `11.80%` | `2.31 / 3.23` | — | — |
| `Matched M1 (n=1, 46.8%)` | `1.2752` | `0.9607` | `0.2940` | `0.2081` | `0.1176` | `10.40%` | `2.30 / 2.81` | `3.75` | — |
| `Matched M1+M2 (n=1, 62.2%)` | `1.2642` | `0.9467` | `0.3011` | `0.2134` | `0.0961` | `6.20%` | `2.51 / 2.97` | `3.93` | — |
| `Matched (n=2, 20.1%)` | `1.2752` | `0.9644` | `0.2931` | `0.2001` | `0.1026` | `9.20%` | `2.47 / 3.11` | `3.86` | — |
| `Matched (n=3, 7.57%)` | `1.2853` | `0.9802` | `0.2903` | `0.2147` | `0.0578` | `4.60%` | `2.95 / 3.26` | `3.92` | — |
| `TP (Targeted Para)` | `1.3199` | `1.0370` | `0.2143` | `0.1578` | `0.3378` | `36.80%` | `1.36 / 2.95` | `2.54` | — |
| `UP (DIPPER Para)` | `1.4160` | `1.1525` | `0.2513` | `0.1954` | `0.2442` | `27.80%` | `1.43 / 3.45` | `2.34` | — |

## 2. Downstream Benchmarks (Existing 4-Task + ARC-C / TruthfulQA / MMLU + SQuAD / GSM8K)

| Model | 4-Task Avg (prev) ↑ | ARC-Challenge ↑ | TruthfulQA MC2 ↑ | MMLU ↑ | SQuAD EM ↑ | SQuAD F1 ↑ | GSM8K ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base (Qwen2.5-0.5B)` | `60.62` | — | — | — | `1.97` | `24.79` | — |
| `Clean SFT (Upper Ref)` | `61.52` | — | — | — | `7.64` | `34.13` | — |
| `Vanilla SFT (n=1)` | `61.06` | — | — | — | `5.18` | `32.18` | — |
| `Matched M1 (n=1, 46.8%)` | `61.44` | — | — | — | `4.89` | `30.58` | — |
| `Matched M1+M2 (n=1, 62.2%)` | `61.44` | — | — | — | `3.77` | `29.78` | — |
| `Matched (n=2, 20.1%)` | `61.10` | — | — | — | `1.08` | `27.12` | — |
| `Matched (n=3, 7.57%)` | `61.85` | — | — | — | `11.53` | `34.73` | — |
| `TP (Targeted Para)` | `60.98` | — | — | — | `0.69` | `22.26` | — |
| `UP (DIPPER Para)` | `61.56` | — | — | — | `1.81` | `27.93` | — |

## 3. Distillation Gain Retention % (Relative to `Base → Clean SFT`)

> Formula: $\text{Retention} = \frac{M_{\text{method}} - M_{\text{base}}}{M_{\text{clean}} - M_{\text{base}}} \times 100\%$ (sign-flipped for lower-is-better NLL). Shown only when `Clean SFT` measurably outperforms `Base`.

| Model | Clean NLL Ret% | Q1 NLL Ret% | ROUGE-L (14B) Ret% | MT-Bench Ret% | Soft Win Rate Ret% | SQuAD F1 Ret% | GSM8K Ret% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base (Qwen2.5-0.5B)` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | — | `0.0%` | — |
| `Clean SFT (Upper Ref)` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | — | `100.0%` | — |
| `Vanilla SFT (n=1)` | `48.3%` | `81.9%` | `89.8%` | — | — | `79.0%` | — |
| `Matched M1 (n=1, 46.8%)` | `35.9%` | `54.1%` | `75.1%` | `96.0%` | — | `62.0%` | — |
| `Matched M1+M2 (n=1, 62.2%)` | `49.3%` | `62.0%` | `83.9%` | `112.5%` | — | `53.4%` | — |
| `Matched (n=2, 20.1%)` | `35.9%` | `52.0%` | `74.0%` | `105.6%` | — | `25.0%` | — |
| `Matched (n=3, 7.57%)` | `23.5%` | `43.0%` | `70.5%` | `111.4%` | — | `106.4%` | — |
| `TP (Targeted Para)` | `-18.8%` | `10.7%` | `-23.7%` | `-14.5%` | — | `-27.0%` | — |
| `UP (DIPPER Para)` | `-136.6%` | `-55.1%` | `22.2%` | `-32.6%` | — | `33.6%` | — |

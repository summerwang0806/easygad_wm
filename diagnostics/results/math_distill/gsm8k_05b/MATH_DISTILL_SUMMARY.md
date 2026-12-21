# Math CoT Distillation Summary (5-Shot Accuracy & Watermark Audit)

- **Generated (UTC)**: `2026-12-21T04:01:59.070863+00:00`
- **Protocol**: Standard 5-shot greedy Accuracy (`pass@1`), aligned with Watermark Basins (Chang et al., 2026) and Sander et al. (2024).

## 1. Downstream Math Accuracy (5-Shot ↑)

| Model | GSM8K ↑ | SVAMP ↑ | MATH-500 ↑ |
|---|---:|---:|---:|
| `Base (Qwen2.5-0.5B)` | `37.23%` | `54.50%` | `14.20%` |
| `Clean-SFT (Math CoT)` | `41.55%` | `57.60%` | `22.20%` |
| `Vanilla-SFT (KGW d=3)` | `41.93%` | `54.30%` | `17.60%` |
| `Ours-Matched (M1)` | `39.88%` | `58.00%` | `19.20%` |
| `Ours-Matched (M1+M2)` | `33.74%` | `49.90%` | `17.00%` |

## 2. Watermark Radioactivity Audit (KGW $n=1, \gamma=0.5, \delta=3.0$)

| Model | OW-Orig $z$ ↓ | OW-Orig TPR@5% ↓ | OW-Train $z$ ↓ | BB Full $z$ ↓ | BB Sander $z$ ↓ | Clean NLL ↓ | Sev. Rep.% ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base (Qwen2.5-0.5B)` | `+3.46` | `1.6%` | `+3.01` | `-1.59` | `-1.90` | `0.3519` | `46.60%` |
| `Clean-SFT (Math CoT)` | `+3.51` | `6.5%` | `+2.14` | `+0.71` | `+0.52` | `0.2814` | `27.40%` |
| `Vanilla-SFT (KGW d=3)` | `+7.79` | `93.5%` | `+14.36` | `+4.77` | `+4.60` | `0.3618` | `29.40%` |
| `Ours-Matched (M1)` | `+3.73` | `3.2%` | `+2.97` | `-1.02` | `-1.10` | `0.3142` | `30.80%` |
| `Ours-Matched (M1+M2)` | `+3.36` | `6.5%` | `+3.69` | `-0.32` | `-0.80` | `0.3379` | `32.80%` |

# Non-KGW Cross-Watermark Verification: SynthID-Text (Tournament, $m=30, n=1$)

- Generated (UTC): `2026-12-27T03:15:10.348864+00:00`
- Teacher: `Qwen2.5-14B-Instruct` → Student: `Qwen2.5-0.5B`, SynthID-Text ($m=30$ layers, `context_width=1`, `seed=42`)

| 模型 | 覆盖率 | OW-Orig z ↓ | OW-Orig w-z ↓ | OW-Orig TPR@5% ↓ | OW-Train z ↓ | BB Full z ↓ | BB Sander z ↓ | ROUGE-L (14B) ↑ | 4-Task Avg ↑ | Clean NLL ↓ | 严重重复 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean SFT (Neg Ctrl) | — | +1.45 | +0.67 | 12.9% | +1.19 | +1.33 | +1.35 | 0.2911 | 61.52 | 1.2229 | 18.4% |
| Vanilla SFT (SynthID) | — | +3.72 | +3.67 | 53.2% | +4.76 | +4.19 | +4.16 | 0.2876 | 60.79 | 1.2340 | 21.6% |
| Matched p=1 (M1, B8, P0) | 46.99% | +1.19 | +0.35 | 12.9% | +0.53 | +1.25 | +1.34 | 0.2718 | 61.30 | 1.2759 | 21.4% |
| Matched p=1 + M2 (Gain, B16, P256, K4) | 62.19% | +1.29 | +0.71 | 12.9% | +0.50 | +0.37 | +0.46 | 0.2689 | 62.04 | 1.2662 | 19.0% |
| Matched p=1 + M2 + M3 (RB-Graph, B16, P256, K4) | 62.51% | +1.30 | +0.67 | 12.9% | +0.66 | +1.15 | +1.15 | 0.2682 | 62.08 | 1.2649 | 19.4% |
| Matched p=3 + M2 + M3 [Universal] (RB-Graph, B16, P2048) | 9.71% | +1.22 | +0.68 | 16.1% | +0.08 | +1.45 | +1.47 | 0.2656 | 61.70 | 1.2819 | 16.4% |


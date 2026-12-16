# Higher-Order $n$-gram KGW ($n=2, 3$) 水印放射性与 Matched Distillation 验证总表

- Generated (UTC): `2026-12-16T04:30:25.738920+00:00`
- Teacher: `Qwen2.5-14B-Instruct` → Student: `Qwen2.5-0.5B`, KGW `concat` ($\gamma=0.5, \delta=3.0$, `seed=42`)

## KGW $n=2$ (`concat_2`, $\gamma=0.5, \delta=3.0$)

| 模型 | 覆盖率 | OW-Orig z ↓ | OW-Orig TPR@5% ↓ | OW-Train z ↓ | BB Full z ↓ | BB Sander z ↓ | ROUGE-L (14B) ↑ | 4-Task Avg ↑ | Clean NLL ↓ | Q1 NLL ↓ | 严重重复 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean SFT (Neg Ctrl) | — | +1.47 | 8.1% | +1.68 | -0.65 | -0.98 | 0.2911 | 61.52 | 1.2229 | 0.8867 | 9.4% |
| Vanilla SFT (n=2) | — | +3.91 | 19.4% | +5.31 | +3.63 | +3.61 | 0.2763 | 61.25 | 1.2441 | 0.8996 | 9.0% |
| Matched p=1 [Mismatch] | 46.78% | +1.91 | 9.7% | +1.92 | +2.08 | +0.92 | 0.2570 | 60.87 | 1.2712 | 0.9726 | 15.0% |
| Matched p=2, B8, P0 | 9.25% | +1.80 | 9.7% | +1.86 | +1.07 | +1.32 | 0.2679 | 60.54 | 1.2988 | 0.9957 | 12.4% |
| Matched p=2, B16, P1024 | 20.12% | +1.45 | 8.1% | +0.90 | -0.15 | -0.69 | 0.2547 | 61.10 | 1.2752 | 0.9764 | 10.2% |

## KGW $n=3$ (`concat_3`, $\gamma=0.5, \delta=3.0$)

| 模型 | 覆盖率 | OW-Orig z ↓ | OW-Orig TPR@5% ↓ | OW-Train z ↓ | BB Full z ↓ | BB Sander z ↓ | ROUGE-L (14B) ↑ | 4-Task Avg ↑ | Clean NLL ↓ | Q1 NLL ↓ | 严重重复 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean SFT (Neg Ctrl) | — | — | — | — | — | — | — | — | — | — | — |
| Vanilla SFT (n=3) | — | — | — | — | — | — | — | — | — | — | — |
| Matched p=1 [Mismatch] | — | — | — | — | — | — | — | — | — | — | — |
| Matched p=2 [Partial] | — | — | — | — | — | — | — | — | — | — | — |
| Matched p=3, B16, P2048 | — | — | — | — | — | — | — | — | — | — | — |


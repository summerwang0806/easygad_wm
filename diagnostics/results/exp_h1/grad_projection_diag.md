# Experiment H1: Gradient Projection Contribution Along $\hat{\Delta}_{\text{wm}}$

- **Eval Point ($\theta_0$)**: `/app/public_models/Qwen2.5-0.5B`
- **Homologous Ref Origin**: `wd_d3f_01_vanilla` | **Task Control**: `clean_warmup_control`
- **Mini-batches**: `128 x bsz=1` (seed=42)

| Stratum | Batches | $-\langle g, u_{\text{wm}}\rangle$ (`mean±std`) | $\cos(-g, u_{\text{wm}})$ | $-\langle g, u_{\text{task}}\rangle$ | $\cos(-g, u_{\text{task}})$ | $\|g\|_2$ |
|---|---:|---:|---:|---:|---:|---:|
| `up_low` | 128 | `-0.1390±0.6431` | `-0.00068±0.00306` | `+0.2009±0.7944` | `+0.00170±0.00406` | `137.24` |
| `up_mid` | 128 | `+0.0523±0.1401` | `+0.00126±0.00233` | `+0.1794±0.2061` | `+0.00403±0.00360` | `44.06` |
| `up_high` | 128 | `+0.0811±0.1240` | `+0.00182±0.00207` | `+0.1894±0.1835` | `+0.00420±0.00321` | `46.62` |

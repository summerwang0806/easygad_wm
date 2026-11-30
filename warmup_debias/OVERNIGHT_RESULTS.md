# Warmup Debiasing Results — fp32 Master Weights (KGW $\gamma=0.5, \delta=3.0$)

> 理想目标：**`TPR@5%FPR` $\to 0\%$**，**`AUROC` 贴近 `0.50`（无反向过冲）**，且 **`ROUGE-L` 不降、`Seq-Rep-3` 不升**。

| 实验 (`exp_name`) | 方法目录 | `TPR@5%FPR` | `TPR@1%FPR` | `AUROC` | `Pooled Rank` | `Pooled z` | `S(k*)` | Dolly `ROUGE-L` | `Seq-Rep-3` | Dolly KGW `z` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wd_d3f_01_vanilla` | `01_vanilla_sft_ctrl` | 100.0% | 100.0% | 1.000 | 1/200 | +3.42 | +0.3399 | — | — | — |
| `wd_d3f_02_poe_uncond` | `02_prompt_blind_poe` | 0.0% | 0.0% | 0.971 | 52/200 | +0.65 | +0.0310 | — | — | — |
| `wd_d3f_03_lexical_sink` | `03_local_lexical_sink` | 100.0% | 100.0% | 1.000 | 1/200 | +3.37 | +0.3458 | — | — | — |
| `wd_d3f_04_cross_loss_sam` | `04_cross_loss_sam` | 100.0% | 100.0% | 1.000 | 1/200 | +3.19 | +0.3204 | — | — | — |
| `wd_d3f_05_curv_adamw` | `05_curvature_damped_adamw` | 0.0% | 0.0% | 0.687 | 156/200 | -0.66 | +0.1981 | — | — | — |
| `wd_d3f_06_head_sam` | `06_output_head_sam` | 100.0% | 99.0% | 1.000 | 1/200 | +2.98 | +0.2556 | — | — | — |
| `wd_d3f_07_entropy_kl` | `07_entropy_kl_anchor` | 91.0% | 67.0% | 1.000 | 1/200 | +2.76 | +0.2507 | — | — | — |

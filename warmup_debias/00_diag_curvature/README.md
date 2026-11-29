# 00_diag_curvature — Step 0 先验曲率与梯度对齐诊断

在不训练任何新模型的前提下（单卡 3~5 分钟），利用已有 checkpoint (`base_qwen25_05b`、`clean_gad_control`、`kgw_delta6_warmup`) 一次性检验两个核心几何假设：
1. **曲率假说**：沿水印残差轴 $u_{\text{wm}}$ 与正交任务轴 $u_{\text{task}}$ 的训练损失二阶曲率对比（全局 + 分层 `early / middle / late_3 / lm_head`）。
2. **无 Prompt 代理假说**：在干净基座 $\theta_0$ 处，无 Prompt 损失梯度 $-\nabla \mathcal{L}_{\text{uncond}}$ 与 $u_{\text{wm}}$ vs $u_{\text{task}}$ 的余弦对齐度。

输出保存在 `results/curvature_diag.md` 与 `results/curvature_diag.json`。

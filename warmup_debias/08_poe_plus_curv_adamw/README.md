# 08_poe_plus_curv_adamw — 组合主线 D1：轻度无 Prompt PoE + 显式 Fisher 曲率阻尼 AdamW

结合第一轮两大胜出方案：
1. 在输出 logits 端用轻度 `poe_alpha=0.3` 剥离无条件水印偏置（不伤流畅度）；
2. 在优化器端用 `damp_beta=1.5` + 补偿学习率 `lr=2.5e-6` 的 Fisher 曲率阻尼抑制参数向水印高曲率维度移动。

# 04_cross_loss_sam — 主线 B1：跨损失 SAM（Cross-Loss SAM）

借鉴 SAM 的两步 Min-Max 扰动机制，把第一步上升扰动方向替换为**无 Prompt 损失梯度 $\nabla \mathcal{L}_{\text{CE}}(y \mid \varnothing)$**，第二步在扰动点 $\theta + \epsilon_{\text{spur}}$ 处对全任务损失 $\mathcal{L}_{\text{CE}}(y \mid x)$ 求梯度更新，显式惩罚任务更新与水印代理梯度的对齐度。零额外参数，不依赖 $n$-gram 长度。

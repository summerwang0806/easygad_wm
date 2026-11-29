# 05_curvature_damped_adamw — 主线 B2：显式 Fisher 曲率阻尼优化器

显式利用二阶对角 Fisher 曲率：维护无 Prompt 代理损失的对角曲率 $F_{\text{spur}} = \text{EMA}(g_{\text{spur}}^2)$，放入 AdamW 分母做曲率阻尼：
$$\Delta \theta = -\eta \cdot \frac{\hat{m}_{\text{task}}}{\sqrt{\hat{v}_{\text{task}}} + \beta \sqrt{\hat{F}_{\text{spur}}} + \epsilon}$$
对水印代理曲率越高的参数维度，有效步长被压得越死；任务专属低伪相关曲率维度自由更新。

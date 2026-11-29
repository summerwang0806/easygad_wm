# 02_prompt_blind_poe — 主线 A1：无 Prompt 偏置吸收（Prompt-Blind PoE / Watermark Sink）

不依赖任何 $n$-gram 窗口长度假设，两步完成：
1. `train_uncond_bias.py`：仅在回答序列 $y$（不给 prompt $x$）上训练轻量无条件模型 $p_{\text{wm}}(y_t \mid y_{<t})$。
2. `train_poe_student.py`：用超额无条件偏置 $\Delta_{\text{uncond}} = \log p_{\text{wm}}(y_t \mid y_{<t}) - \log p_{\theta_0}(y_t \mid y_{<t})$ 与主学生做 PoE 联合计算 CE；Warmup 结束后直接丢弃辅助模型，仅保存干净主学生。

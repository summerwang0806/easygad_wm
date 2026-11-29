# 03_local_lexical_sink — 主线 A2：MemSinks 改造版（局部词法 Watermark Sink）

借鉴 MemSinks 的“训练期隔离、训完即删”范式，将路由键从 Sequence-ID 改造为**局部前文 $(y_{t-1}, y_{t-2})$**：
- 训练期挂载一个零初始化、高学习率（`50x`）的轻量瓶颈 MLP Sink，仅接收前 2 个 token 的 embedding（完全看不到 prompt $x$），输出残差 logits 叠加到学生输出端；
- 跨 prompt 一致的局部水印偏置被 Sink 抢先吸走，任务语义留在主干；Warmup 结束直接丢弃 Sink。

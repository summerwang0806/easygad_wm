# 06_output_head_sam — 主线 B3：分层定向 SAM（Output-Head / Late-Layer SAM）

仅对最后 3 层 Transformer Block 与 `lm_head` 施加较大扰动半径 $\rho=0.10$ 的 SAM（压平高频词表绿词边界的 Hessian 曲率），中前层语义与推理层保持正常 AdamW 更新。

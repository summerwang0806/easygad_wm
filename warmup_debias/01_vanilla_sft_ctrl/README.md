# 01_vanilla_sft_ctrl — 标准 Vanilla Warmup SFT 对照基线

使用与所有去偏方案完全一致的纯 PyTorch 训练管线、超参（`batch_size=8`, `lr=1e-6`, `grad_clip=0.2`, `1 epoch`）与数据（`dolly15k_qwen2_5_14b_kgw_gamma0.5_delta6_train.parquet`），作为严格公平的对照组。

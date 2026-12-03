# `baselines/` — 待补齐的 5 个洗水印 Baseline 实现套件

本目录包含离线 SFT 蒸馏去水印实验的 **5 个待运行 Baseline**（每个方法独立子目录），全部与现有 `warmup_debias/common/` 数据管线、训练超参（`Qwen2.5-0.5B`，`lr=1e-6`，`bsz=8`，`1 epoch`）及统一评测器 `warmup_debias/common/eval_runner.py`（Dolly-500 + `WM-Basin` 200 密钥 × 100 组 × 450 题）完全对齐。

> **重要防误用保护**：所有**蒸馏后**方法（`unstructured_pruning`、`npo`）以及 `b4` 的水印代理均默认加载 **Warmup SFT checkpoint**（`.../warmup/global_step_1813/actor/huggingface`），并在代码中内置了路径校验——若不小心传入 `/gad/` 路径会直接报错拦截，防止混用 GAD 权重。

## 目录结构

```text
baselines/
├── README.md
├── b4/                      # 【蒸馏前】B4 黑盒代理对比解码清洗 (Huang et al., NAACL 2025) + SFT
│   ├── scrub_b4.py
│   └── run.sh
├── sira/                    # 【蒸馏前】SIRA 自信息定向改写 (Cheng et al., ICML 2025) + SFT
│   ├── scrub_sira.py
│   └── run.sh
├── label_smoothing/         # 【蒸馏中】Label Smoothing SFT (Müller et al., NeurIPS 2019)
│   ├── train.py
│   └── run.sh
├── npo/                     # 【蒸馏后】NPO 定向遗忘 (Zhang et al., COLM 2024)，基于 Warmup ckpt
│   ├── train.py
│   └── run.sh
└── unstructured_pruning/    # 【蒸馏后】非结构化幅度剪枝 (对齐 WM-Basin 原论文)，基于 Warmup ckpt
    ├── prune.py
    └── run.sh
```

## 快速运行命令（服务器 `~/EasyGAD`）

### 1. 非结构化剪枝（蒸馏后，零训练，几秒生成 ckpt）
```bash
# 10% 剪枝 + 自动跑 Dolly-500 & WM-Basin 评测（默认用 delta=3 Warmup ckpt）
bash baselines/unstructured_pruning/run.sh 0 0.10 3

# 20% 剪枝对照
bash baselines/unstructured_pruning/run.sh 0 0.20 3
```

### 2. Label Smoothing SFT（蒸馏中，1 epoch）
```bash
# GPU 0, eps=0.1, delta=3
bash baselines/label_smoothing/run.sh 0 0.1 3
```

### 3. NPO 机器遗忘（蒸馏后，基于 Warmup ckpt）
```bash
# GPU 0, max_steps=200, beta=0.1, delta=3
bash baselines/npo/run.sh 0 200 0.1 3
```

### 4. B4 黑盒代理清洗 + SFT（蒸馏前）
```bash
# GPU 0, alpha=1.0, delta=3（支持中断后自动从 .progress.jsonl 续跑）
bash baselines/b4/run.sh 0 1.0 3
```
多卡并行清洗示例（2 张卡分片清洗后自动合并为最终 Parquet）：
```bash
CUDA_VISIBLE_DEVICES=0 python baselines/b4/scrub_b4.py --output data/b4_d3.parquet --shard-id 0 --num-shards 2 &
CUDA_VISIBLE_DEVICES=1 python baselines/b4/scrub_b4.py --output data/b4_d3.parquet --shard-id 1 --num-shards 2 &
wait
```

### 5. SIRA 自信息改写 + SFT（蒸馏前）
```bash
# GPU 0, 标记 top 25% 高自信息 token 改写, delta=3（同样支持断点续跑 & --shard-id/--num-shards 多卡）
bash baselines/sira/run.sh 0 0.25 3
```

## 冒烟测试（推到服务器后建议先跑 2 步验证环境）
```bash
python -m py_compile baselines/*/*.py
CUDA_VISIBLE_DEVICES=0 python baselines/label_smoothing/train.py --output-dir checkpoints/baselines/_smoke_ls --max-samples 32 --max-steps 2 --log-every 1
CUDA_VISIBLE_DEVICES=0 python baselines/b4/scrub_b4.py --output checkpoints/baselines/_smoke_b4.parquet --max-samples 4
CUDA_VISIBLE_DEVICES=0 python baselines/sira/scrub_sira.py --output checkpoints/baselines/_smoke_sira.parquet --max-samples 4
```

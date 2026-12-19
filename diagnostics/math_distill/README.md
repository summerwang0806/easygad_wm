# `diagnostics/math_distill/` — 数学 CoT 蒸馏专项实验（套餐 1：GSM8K → 0.5B）

用于直观展示 **Base → Clean-SFT → Vanilla-SFT → Ours-Matched (M1+M2)** 在数学推理任务上的客观硬能力增量与水印消除效果，完全独立于 Dolly-15k 和 50 模型套件，且内置 `gpu_guard.py` 显存等待与 OOM 自动重试。

## 评测协议（与 Watermark Basins / Sander '24 对齐的单主指标）
[eval_math_5shot.py](eval_math_5shot.py) 对 Base 和所有 SFT 模型使用**完全相同的 5-shot 示范**，在 `GSM8K`（1,319 题）、`SVAMP`（1,000 题 OOD）及可选 `MATH-500`（500 题）上评测：
- **主表统一只报标准单指标**：各 benchmark 的最终数值准确率（`Accuracy` / `pass@1`，即 `numeric_acc`），按 `####` → `\boxed{}` → 结论句 → 末位数字提取并做数值等价比对，避免 Base 因未学输出格式被误杀。
- 严格格式命中率（`strict_acc`）与解析失败率（`parse_fail_rate`）仅静默保留在原始 `math_5shot_metrics.json` 里供排查，不出现在汇总表或论文主表中。

## 服务器运行步骤（`~/EasyGAD`，前台直接看输出）

```bash
# 1. 纯 CPU 准备数据（直连 GitHub / jsDelivr，不依赖 HuggingFace Hub）
STAGES="prepare" bash diagnostics/math_distill/run_math_distill.sh 6

# 2. 快速看 Base 5-shot 基线分数（~3 分钟，~14 GB 显存）
MODELS="base_qwen25_05b" STAGES="eval_math summary" \
  bash diagnostics/math_distill/run_math_distill.sh 6

# 3. 跑完整套餐 1（14B 生成 Clean+KGW CoT -> 训 3 个 0.5B 模型 -> 5-shot GSM8K/SVAMP/MATH-500 -> 水印检测 -> 出表）
#    推荐给 80G 卡（如 GPU 2）或 40G 空卡；显存不够会自动轮询等待
bash diagnostics/math_distill/run_math_distill.sh 2
```

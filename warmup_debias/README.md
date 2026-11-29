# `warmup_debias` — Warmup SFT 防入水印盆地实验套件（不改原始文本）

本目录用于系统验证 **不修改原始训练文本、仅在 Warmup SFT 阶段操作** 的 7 组去偏/防入盆方法（统一在 `Qwen2.5-0.5B` + KGW $\gamma=0.5, \delta=3.0$ `dolly15k_qwen2_5_14b_kgw_gamma0.5_delta3_newtrain.parquet` 上公平对比），并自动衔接 `wm_test`（Dolly 质量 + KGW 得分）与 `wm_basin`（200 密钥 × 100 组 × 450 题黑盒审计）。

## 目录结构

```text
warmup_debias/
├── common/                     # 共享数据管线（条件+无Prompt双视图）、训练工具、统一评测器
├── 00_diag_curvature/          # 【Step 0 先验诊断】5分钟测已有模型的水印轴曲率与梯度对齐
├── 01_vanilla_sft_ctrl/        # 【对照】纯 PyTorch 标准 Warmup SFT 基线
├── 02_prompt_blind_poe/        # 【主线 A1】无 Prompt 偏置吸收 (Prompt-Blind PoE / Sink)
├── 03_local_lexical_sink/      # 【主线 A2】MemSinks 改造版：局部词法临时 Sink（训完卸载）
├── 04_cross_loss_sam/          # 【主线 B1】跨损失 SAM（沿无 Prompt 梯度上升，任务梯度下降）
├── 05_curvature_damped_adamw/  # 【主线 B2】显式 Fisher 曲率阻尼 AdamW
├── 06_output_head_sam/         # 【主线 B3】分层定向 SAM（仅末 3 层 + lm_head 做曲率滤波）
├── 07_entropy_kl_anchor/       # 【对照 C1】干净基座 θ_0 熵自适应 KL 锚定 SFT
└── scripts/
    ├── run_preflight_diag.sh   # 第一步：5分钟先验诊断 + 2-step 冒烟验证
    ├── run_overnight_3gpu.sh   # 第二步：GPU 0/1/2 三卡并行整晚跑完 7 组训练 + 全量评测
    └── summarize_all.py        # 自动生成汇总总表 OVERNIGHT_RESULTS.md
```

## 服务器运行步骤（`~/EasyGAD`）

### 第一步：先跑 5 分钟先验验证 + 冒烟测试（GPU 0）
```bash
cd ~/EasyGAD && git pull
bash warmup_debias/scripts/run_preflight_diag.sh 0
```
确认输出 `curvature_diag.md` 且看到 `PREFLIGHT PASSED!` 后，即可提交整晚三卡并行实验。

### 第二步：提交三卡（GPU 0, 1, 2）整晚并行全量运行
```bash
nohup bash warmup_debias/scripts/run_overnight_3gpu.sh > warmup_debias/overnight_master.log 2>&1 &
```
* 实时看三张卡进度：
  ```bash
  tail -f checkpoints/warmup_debias_delta3/logs/gpu0.log
  tail -f checkpoints/warmup_debias_delta3/logs/gpu1.log
  tail -f checkpoints/warmup_debias_delta3/logs/gpu2.log
  ```
* 所有模型权重和评测原始产物均保存在 `/app/wwx/EasyGAD/checkpoints/warmup_debias_delta3/`（已被 `.gitignore` 忽略，不污染 git）；
* 明天早上直接看汇总总表：`warmup_debias/OVERNIGHT_RESULTS.md`（以及 `wm_basin/results/mw100_summary.md`）。

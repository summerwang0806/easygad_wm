# `11_matched_distillation` — 方法 2：不估计方向的同前驱词配对蒸馏（`matched_loss`）

将自回归交叉熵按概率链式法则无超参拆解为：
1. **内容词配对对比损失（`matched_loss`）**：跨样本匹配具有相同前驱词 `prev` 的位置对（含 `<|im_start|>assistant\n` 后的首词边界），最小化交叉得分差 `softplus(-[(s_1(a)-s_1(b)) + (s_2(b)-s_2(a))])`，使任何仅依赖前驱词的加性水印偏置 `bias[prev, v]` 在损失和梯度中**代数精确抵消为 `0`**；同时采用微批次稀疏聚合，在 `micro_batch_size=2` 显存开销下精确实现全 `batch_size` 跨样本配对。
2. **停止符危险率损失（`stop_loss`，链式法则精确权重 `1.0`）**：在每个有效位置对二元事件 `I[y_t == EOS]` 做 `BCEWithLogits(s(EOS) - logsumexp_{v!=EOS} s(v))`，不读取任何非 `EOS` 水印词身份，确保生成长度与正常停顿。

## 服务器一键运行（跳过慢速 4.5 万题 WM-Basin 黑盒审计，直出 4 组快指标 + 3D/1D 盆地图）

在服务器 `~/EasyGAD` 目录下选任意一张空闲 GPU（例如 `0` 号卡）：

```bash
cd ~/EasyGAD
bash warmup_debias/11_matched_distillation/run_server_fast.sh 0
```

如需后台挂起运行并看日志：

```bash
nohup bash warmup_debias/11_matched_distillation/run_server_fast.sh 0 > matched_fast.log 2>&1 &
tail -f matched_fast.log
```

### 可选环境变量（想测更大配对池或多伙伴降方差时一行切换）

```bash
# 例如把配对池扩大到 16、每个位置抽 4 个跨样本伙伴（显存仍保持 micro_bsz=2）：
BATCH_SIZE=16 NUM_PARTNERS=4 bash warmup_debias/11_matched_distillation/run_server_fast.sh 0
```

## 产出文件位置

- **四维并排对比总表（含与 `Base` / `Clean-Warmup` / `Vanilla SFT` / `UP` / `TP` / `Ours-ConfReg` 对照）**：
  `diagnostics/results/matched_distillation/FAST_RESULTS.md`
- **3D + 1D 水印盆地图（统一半径 `--own-axis --invert-z`）**：
  `diagnostics/results/matched_distillation/<model_name>/basin_<model_name>.png`
- **模型权重**：
  `checkpoints/warmup_debias_matched/<model_name>/hf_model`

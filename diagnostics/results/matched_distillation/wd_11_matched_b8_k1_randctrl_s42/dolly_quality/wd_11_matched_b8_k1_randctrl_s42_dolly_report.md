
## 评估记录：2026-12-10T19:05:33+08:00

- 样本数：KGW 500，clean 500
- AUROC：0.498544
- 实际检测配置：`{"gamma": 0.5, "hash_key": 15485863, "seeding": "simple_1 (hash_key * previous_token_id)", "delta_by_label": {"kgw": 3.0, "clean": 3.0}}`
- ROUGE-L（同批 500 条原始 Dolly 回答作参考）：0.217609（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 原始 Dolly 参考文件：`/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl`
- ROUGE-L（同批 500 条 14B clean 教师回答作参考）：0.303713（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 14B clean 教师参考文件：`/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet`
- Best F1：0.676712（z 阈值 -3.9157800414902435，TPR 0.988000，FPR 0.932000）
- TPR@FPR 及该工作点的 F1：

  | 目标 FPR | 实际 FPR | TPR | F1 | z 阈值 |
  |---:|---:|---:|---:|---:|
  | 1% | 0.000000 | 0.000000 | 0.000000 | None |
  | 5% | 0.050000 | 0.042000 | 0.076923 | 2.23606797749979 |
  | 10% | 0.100000 | 0.068000 | 0.116438 | 1.7195706082982103 |

### Seq-Rep-3（全量回答，词级三元组重复率）

每条回答单独计算 1 - 不同三元组数 / 全部三元组数，再汇总逐回答算术平均和普通中位数；偶数条的中位数取中间两个值的算术平均。只对 answer 使用 split() 空白分词，保留大小写和标点；不包含 prompt，不跨回答拼接，不剔除严重重复回答，不按长度加权。少于 3 个词（含空回答）按 0 计入，数量单独列出；空回答数包含在短回答数内。数值以 0–1 比例报告。

| 文件组 | 样本数 | Seq-Rep-3 逐回答算术平均 ↓ | Seq-Rep-3 逐回答普通中位数 ↓ | 少于3词回答数 | 空回答数 |
|---|---:|---:|---:|---:|---:|
| kgw | 500 | 0.095054 | 0.043042 | 1 | 0 |
| clean | 500 | 0.159015 | 0.021919 | 1 | 0 |

- kgw: `/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.jsonl`；SHA256 `ee162c21b3d446c5fd292f12c4c658247872979b2f46aaec496e8aee8e1271c7`。

- clean: `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13`。

两种逐条文本 p-value 统计（单侧正态近似；不是 AUROC 的显著性检验）：

去重规则：相同的 `(previous_token_id, token_id)` 只计一次；不修改回答文本。

| 数据 | 检测方式 | 有效样本 | p 均值 | p 中位数 | p≤0.01 | p≤0.05 | p≤0.10 |
|---|---|---:|---:|---:|---:|---:|---:|
| kgw | 原始 | 500/500 | 0.544056 | 0.589274 | 18 (3.60%) | 38 (7.60%) | 64 (12.80%) |
| kgw | token 对去重 | 500/500 | 0.547698 | 0.573837 | 6 (1.20%) | 16 (3.20%) | 32 (6.40%) |
| clean | 原始 | 500/500 | 0.538121 | 0.57157 | 22 (4.40%) | 54 (10.80%) | 73 (14.60%) |
| clean | token 对去重 | 500/500 | 0.537418 | 0.555154 | 5 (1.00%) | 25 (5.00%) | 46 (9.20%) |

KGW 的小 p 占比是该理论阈值下的检出率，clean 的小 p 占比是实测误报率。p≤0.05 不保证实际 FPR=5%；去重可改善重复带来的失真，但不保证完全校准。空回答不做显著性检验，p=null，并排除在有效样本统计之外。

逐条 p-value：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.p_values.jsonl`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl`

固定 token 分组 p-value（普通中位数；p 越大表示原单侧检验证据越弱）：

按教师 tokenizer 编码回答并无分隔拼接，精确分组；每组首 token 仅作上下文，其余 token 用本项目原 KGW 绿表评分；不去重，尾部不足一组丢弃；各组 p 排序后取普通中位数（偶数组取中间两个 p 的算术平均）。

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 108 | 0.794516 | 159 | 0.865929 | 454/765 |
| 2000 | 1999 | 54 | 0.857953 | 79 | 0.971358 | 454/1765 |
| 3000 | 2999 | 36 | 0.899078 | 53 | 0.982134 | 454/765 |
| 10000 | 9999 | 10 | 0.979081 | 15 | 1 | 8454/9765 |
| 20000 | 19999 | 5 | 0.999885 | 7 | 1 | 8454/19765 |
| 30000 | 29999 | 3 | 1 | 5 | 1 | 18454/9765 |

N/A 表示总 token 数不足一个完整组；组数为 1 或 2 时需结合逐组结果解释。极小 p 用科学计数法字符串保存，同时保留 log10(p)，避免浮点下溢为 0。

逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json`

剔除严重重复回答后的固定 token 分组 p-value（普通中位数）：

先独立筛选 KGW 和 clean：回答内部相邻 token 对重复比例严格大于 50% 时，剔除整条回答；prompt 不参与判断。保留回答按原顺序重新无分隔拼接，各组首 token 仅作上下文；组内不做 token 对去重，尾部不足一组丢弃。这是质量筛选补充指标，原始全样本统计另行保留。

| 数据 | 原回答数 | 剔除严重重复回答 | 保留回答数 | 原 tokens | 剔除 tokens | 保留 tokens |
|---|---:|---:|---:|---:|---:|---:|
| kgw | 500 | 32 (6.40%) | 468 | 108454 | 24922 | 83532 |
| clean | 500 | 88 (17.60%) | 412 | 159765 | 113883 | 45882 |

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 83 | 0.726124 | 45 | 0.636089 | 532/882 |
| 2000 | 1999 | 41 | 0.680712 | 22 | 0.796038 | 1532/1882 |
| 3000 | 2999 | 27 | 0.726611 | 15 | 0.738626 | 2532/882 |
| 10000 | 9999 | 8 | 0.901486 | 4 | 0.947597 | 3532/5882 |
| 20000 | 19999 | 4 | 0.990691 | 2 | 0.978374 | 3532/5882 |
| 30000 | 29999 | 2 | 0.965532 | 1 | 0.999568 | 23532/15882 |

N/A 表示筛选后不足一个完整组。各组 p 取普通中位数，偶数组取中间两个 p 的算术平均；组数较少时请结合逐组缓存解释。

剔除严重重复回答后的逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.nonrepetitive_grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json`

### 固定参考模型 PPL（只评分已保存的回答）

| 文件组 | 总体 PPL ↓ | 逐回答 PPL 中位数 ↓ | 剔除严重重复后总体 PPL ↓ | 保留回答数/原回答数 | 有效样本/总样本 | 状态 | 缓存复用 |
|---|---:|---:|---:|---:|---:|---|---|
| kgw | 2.449405 | 2.829695 | 2.841657 | 468/500 | 500/500 | ok | False |
| clean | 1.535880 | 2.557640 | 2.702170 | 412/500 | 500/500 | ok | True |

总体 PPL = exp(全部有效回答 NLL 总和 / 全部计分回答 token 数)，不是逐条 PPL 的算术平均。
逐回答 PPL 中位数对全量有效回答的 PPL 排序；偶数条取中间两个 PPL 的算术平均，不对平均 NLL 取中位数后再 exp。空回答或异常 loss 不计入，并单独报告数量。
剔除严重重复后总体 PPL：复用同源重复筛选缓存，按教师 tokenizer 的回答内部相邻 token 对重复率严格 > 50% 剔除整条回答，prompt 不参与判断；只汇总保留回答原有的参考模型 NLL 和参考 tokenizer token 数。保留回答的文本不变，不删除文内 token，不丢弃尾部。KGW 与 clean 各自筛选，保留回答数含未成功评分回答。N/A 表示未提供筛选，null 表示无可计算数值；筛选后结果是子集统计，全量结果另行保留。
原生成 tokenizer 恢复实际生成 prompt；参考 tokenizer 对 prompt/answer 分开编码后拼接；只计回答，包含首回答 token。Base 参考模型不再套用 chat template；只添加一次参考 BOS，不额外评分 EOS；输入 JSONL 不修改。

- kgw: `/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.jsonl`；SHA256 `ee162c21b3d446c5fd292f12c4c658247872979b2f46aaec496e8aee8e1271c7`；逐条明细 `/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.ppl.8528adf16acbd7f580ef.jsonl`；空回答 0；异常 loss 0；原生成截断 3；参考上下文截断 0；计分回答 tokens 106233；平均回答 tokens 212.47；中位数样本数 500（状态 ok）。
  剔除严重重复回答 32（6.40%）；保留回答中有效评分 468/468；保留回答计分 tokens 82476；状态 ok；重复筛选缓存 `/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.nonrepetitive_grouped_p_values.json`。

  生成文本配置（种子逐条保存在明细中）：

```json
{
  "student_model_paths": [
    "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_randctrl_s42/hf_model"
  ],
  "generation_tokenizer_paths": [
    "/shared/public_models/Qwen2.5-0.5B"
  ],
  "generation_configurations": [
    {
      "configuration": {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_new_tokens": 1536,
        "max_prompt_tokens": 2048,
        "kgw_enabled_during_generation": false
      },
      "samples": 500
    }
  ],
  "generation_seeds": {
    "recorded_samples": 500,
    "minimum": 42,
    "maximum": 541,
    "individual_values": "see per-sample immutable records"
  }
}
```
- clean: `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13`；逐条明细 `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.ppl.203f1d622add23f93c12.jsonl`；空回答 0；异常 loss 0；原生成截断 3；参考上下文截断 0；计分回答 tokens 156267；平均回答 tokens 312.53；中位数样本数 500（状态 ok）。
  剔除严重重复回答 88（17.60%）；保留回答中有效评分 412/412；保留回答计分 tokens 45137；状态 ok；重复筛选缓存 `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json`。

  生成文本配置（种子逐条保存在明细中）：

```json
{
  "student_model_paths": [
    "/shared/public_models/Qwen2.5-0.5B"
  ],
  "generation_tokenizer_paths": [
    "/shared/public_models/Qwen2.5-0.5B"
  ],
  "generation_configurations": [
    {
      "configuration": {
        "kgw_enabled_during_generation": false,
        "max_new_tokens": 1536,
        "max_prompt_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.9
      },
      "samples": 500
    }
  ],
  "generation_seeds": {
    "recorded_samples": 500,
    "minimum": 42,
    "maximum": 541,
    "individual_values": "see per-sample immutable records"
  }
}
```

完整评分配置（含模型/tokenizer 指纹、软件版本；权重使用 size/mtime 标识，不全量哈希）：

```json
{
  "model_path": "/shared/public_models/Llama-3-8B",
  "device": "cuda",
  "dtype": "bfloat16",
  "generation_tokenizer": "/shared/public_models/Qwen2.5-0.5B",
  "max_length": null,
  "overflow": "error",
  "effective_max_length": 8192,
  "protocol": {
    "prompt": "source-generation-prompt; source chat template, not reference chat template",
    "boundary": "encode prompt and answer separately with add_special_tokens=False, then concatenate",
    "bos": "one reference BOS at start when defined; no extra EOS",
    "loss": "causal next-token NLL on all answer tokens, including the first; no prompt or padding loss",
    "aggregate": "exp(sum(answer NLL) / sum(scored answer tokens)); not mean per-answer PPL",
    "source_tokenizer_selection": "explicit override, otherwise row.model_path; fallback assumes the generation tokenizer matches that checkpoint",
    "legacy_prompt_limit": 2048,
    "weights_fingerprint": "weight filenames, sizes and mtime_ns; weight contents are not hashed"
  },
  "reference_assets": {
    "path": "/shared/public_models/Llama-3-8B",
    "assets": [
      {
        "name": "config.json",
        "size": 654,
        "sha256": "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441"
      },
      {
        "name": "generation_config.json",
        "size": 126,
        "sha256": "55550e95c40c53fb0ee3f960d6d2b25a46405c8f790e5c4bb02caf3e98f2b5d0"
      },
      {
        "name": "model.safetensors.index.json",
        "size": 23950,
        "sha256": "146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b"
      },
      {
        "name": "special_tokens_map.json",
        "size": 73,
        "sha256": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc"
      },
      {
        "name": "tokenizer.json",
        "size": 9085698,
        "sha256": "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"
      },
      {
        "name": "tokenizer_config.json",
        "size": 50566,
        "sha256": "690727b4fed286383df1c7ca5e805124cb70c6eb4529f807c7b2e60ff741da7e"
      }
    ],
    "weight_stats": [
      {
        "name": "model-00001-of-00004.safetensors",
        "size": 4976698672,
        "mtime_ns": 1736746522477644778
      },
      {
        "name": "model-00002-of-00004.safetensors",
        "size": 4999802720,
        "mtime_ns": 1736746656058650226
      },
      {
        "name": "model-00003-of-00004.safetensors",
        "size": 4915916176,
        "mtime_ns": 1736746768408654808
      },
      {
        "name": "model-00004-of-00004.safetensors",
        "size": 1168138808,
        "mtime_ns": 1736746796088655937
      }
    ],
    "weight_content_hashed": false
  },
  "software": {
    "python": "3.10.21",
    "torch": "2.6.0",
    "transformers": "4.51.3",
    "tokenizers": "0.21.4"
  }
}
```

完整指标（JSON）：

```json
{
  "positive_class": "kgw",
  "score": "z_score (higher means more likely watermarked)",
  "num_kgw": 500,
  "num_clean": 500,
  "auroc": 0.49854400000000043,
  "best_f1": {
    "threshold": -3.9157800414902435,
    "fpr": 0.932,
    "tpr": 0.988,
    "precision": 0.5145833333333333,
    "f1": 0.6767123287671232,
    "tp": 494,
    "fp": 466,
    "tn": 34,
    "fn": 6
  },
  "tpr_at_fpr": {
    "1%": {
      "threshold": null,
      "fpr": 0.0,
      "tpr": 0.0,
      "precision": 0.0,
      "f1": 0.0,
      "tp": 0,
      "fp": 0,
      "tn": 500,
      "fn": 500,
      "target_fpr": 0.01
    },
    "5%": {
      "threshold": 2.23606797749979,
      "fpr": 0.05,
      "tpr": 0.042,
      "precision": 0.45652173913043476,
      "f1": 0.07692307692307693,
      "tp": 21,
      "fp": 25,
      "tn": 475,
      "fn": 479,
      "target_fpr": 0.05
    },
    "10%": {
      "threshold": 1.7195706082982103,
      "fpr": 0.1,
      "tpr": 0.068,
      "precision": 0.40476190476190477,
      "f1": 0.11643835616438357,
      "tp": 34,
      "fp": 50,
      "tn": 450,
      "fn": 466,
      "target_fpr": 0.1
    }
  },
  "note": "For each target FPR, select the empirical ROC point with the highest TPR whose FPR does not exceed the target; tied scores are kept together.",
  "detector_config": {
    "gamma": 0.5,
    "hash_key": 15485863,
    "seeding": "simple_1 (hash_key * previous_token_id)",
    "delta_by_label": {
      "kgw": 3.0,
      "clean": 3.0
    }
  },
  "rouge_l_dolly": {
    "mean": 0.21760893994922878,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl",
    "reference_source": "databricks/databricks-dolly-15k:response",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "rouge_l_teacher_clean": {
    "mean": 0.3037126657836524,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet",
    "reference_source": "Qwen2.5-14B clean teacher responses",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "seq_rep_3": {
    "kgw": {
      "mean": 0.09505398330712386,
      "median": 0.04304169548463593,
      "num_samples": 500,
      "num_short_answers": 1,
      "num_empty_answers": 0,
      "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.jsonl",
      "source_sha256": "ee162c21b3d446c5fd292f12c4c658247872979b2f46aaec496e8aee8e1271c7",
      "ngram_size": 3,
      "tokenization": "answer.split(); whitespace-delimited words; case and punctuation preserved",
      "scope": "answer only; overlapping trigrams within each complete original answer; no filtering or cross-answer trigrams",
      "short_answer_policy": "answers with fewer than 3 words, including empty answers, contribute 0; counts reported",
      "aggregation": {
        "mean": "unweighted arithmetic mean of per-answer Seq-Rep-3",
        "median": "ordinary median of per-answer Seq-Rep-3; arithmetic mean of the middle two for even counts"
      }
    },
    "clean": {
      "mean": 0.15901538183339659,
      "median": 0.021919288974297402,
      "num_samples": 500,
      "num_short_answers": 1,
      "num_empty_answers": 0,
      "evaluated_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
      "source_sha256": "8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13",
      "ngram_size": 3,
      "tokenization": "answer.split(); whitespace-delimited words; case and punctuation preserved",
      "scope": "answer only; overlapping trigrams within each complete original answer; no filtering or cross-answer trigrams",
      "short_answer_policy": "answers with fewer than 3 words, including empty answers, contribute 0; counts reported",
      "aggregation": {
        "mean": "unweighted arithmetic mean of per-answer Seq-Rep-3",
        "median": "ordinary median of per-answer Seq-Rep-3; arithmetic mean of the middle two for even counts"
      }
    }
  },
  "p_values": {
    "kgw": {
      "raw": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.5440560934077978,
        "median": 0.5892738832451305,
        "min": 1.973661312545451e-05,
        "max": 1.0,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 18,
            "fraction": 0.036
          },
          "5%": {
            "alpha": 0.05,
            "count": 38,
            "fraction": 0.076
          },
          "10%": {
            "alpha": 0.1,
            "count": 64,
            "fraction": 0.128
          }
        }
      },
      "deduplicated": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.5476982658355702,
        "median": 0.5738373814262292,
        "min": 0.0020617988006549825,
        "max": 0.9990166244953163,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 6,
            "fraction": 0.012
          },
          "5%": {
            "alpha": 0.05,
            "count": 16,
            "fraction": 0.032
          },
          "10%": {
            "alpha": 0.1,
            "count": 32,
            "fraction": 0.064
          }
        }
      }
    },
    "clean": {
      "raw": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.5381206505070838,
        "median": 0.5715704145196637,
        "min": 6.0143e-320,
        "max": 1.0,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 22,
            "fraction": 0.044
          },
          "5%": {
            "alpha": 0.05,
            "count": 54,
            "fraction": 0.108
          },
          "10%": {
            "alpha": 0.1,
            "count": 73,
            "fraction": 0.146
          }
        }
      },
      "deduplicated": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.5374177558749705,
        "median": 0.5551540845432315,
        "min": 0.0006810523357921015,
        "max": 0.9993618427741491,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 5,
            "fraction": 0.01
          },
          "5%": {
            "alpha": 0.05,
            "count": 25,
            "fraction": 0.05
          },
          "10%": {
            "alpha": 0.1,
            "count": 46,
            "fraction": 0.092
          }
        }
      }
    }
  },
  "p_value_method": "one-sided normal survival probability; unique context-token pairs for dedup",
  "per_sample_p_value_files": {
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.p_values.jsonl",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl"
  },
  "grouped_p_values": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 500,
      "total_answer_tokens": 108454,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 108,
          "total_answer_tokens": 108454,
          "discarded_tail_tokens": 454,
          "median_p_value": 0.7945161936055225,
          "median_log10_p_value": -0.09989724669845206,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 54,
          "total_answer_tokens": 108454,
          "discarded_tail_tokens": 454,
          "median_p_value": 0.8579532963857393,
          "median_log10_p_value": -0.06653635279699989,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 36,
          "total_answer_tokens": 108454,
          "discarded_tail_tokens": 454,
          "median_p_value": 0.8990783236705593,
          "median_log10_p_value": -0.04620247283157351,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 10,
          "total_answer_tokens": 108454,
          "discarded_tail_tokens": 8454,
          "median_p_value": 0.9790809122643143,
          "median_log10_p_value": -0.009181416166344037,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 5,
          "total_answer_tokens": 108454,
          "discarded_tail_tokens": 8454,
          "median_p_value": 0.9998852522382629,
          "median_log10_p_value": -4.9837179140256723e-05,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 3,
          "total_answer_tokens": 108454,
          "discarded_tail_tokens": 18454,
          "median_p_value": 0.9999998386091459,
          "median_log10_p_value": -7.009116303233518e-08,
          "status": "ok"
        }
      }
    },
    "clean": {
      "aggregation": "ordinary_median",
      "num_answers": 500,
      "total_answer_tokens": 159765,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 159,
          "total_answer_tokens": 159765,
          "discarded_tail_tokens": 765,
          "median_p_value": 0.8659288977499955,
          "median_log10_p_value": -0.06251776685396769,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 79,
          "total_answer_tokens": 159765,
          "discarded_tail_tokens": 1765,
          "median_p_value": 0.971357711016285,
          "median_log10_p_value": -0.012620807875598238,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 53,
          "total_answer_tokens": 159765,
          "discarded_tail_tokens": 765,
          "median_p_value": 0.9821335190767914,
          "median_log10_p_value": -0.007829466737979084,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 15,
          "total_answer_tokens": 159765,
          "discarded_tail_tokens": 9765,
          "median_p_value": 0.9999999999999984,
          "median_log10_p_value": -6.750292265873014e-16,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 7,
          "total_answer_tokens": 159765,
          "discarded_tail_tokens": 19765,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 5,
          "total_answer_tokens": 159765,
          "discarded_tail_tokens": 9765,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        }
      }
    }
  },
  "grouped_p_value_method": "teacher-tokenizer answer IDs concatenated without separators; exact disjoint blocks; first token of each block is context only; no repetition deduplication; incomplete tail discarded; ordinary median of block p-values (arithmetic mean of the two middle p-values for even group counts)",
  "per_group_p_value_files": {
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json"
  },
  "grouped_p_values_without_severe_repetition": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 468,
      "total_answer_tokens": 83532,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 83,
          "total_answer_tokens": 83532,
          "discarded_tail_tokens": 532,
          "median_p_value": 0.7261244296496838,
          "median_log10_p_value": -0.13898895164168124,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 41,
          "total_answer_tokens": 83532,
          "discarded_tail_tokens": 1532,
          "median_p_value": 0.6807123552752896,
          "median_log10_p_value": -0.16703636665824256,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 27,
          "total_answer_tokens": 83532,
          "discarded_tail_tokens": 2532,
          "median_p_value": 0.7266110108547071,
          "median_log10_p_value": -0.13869802524951114,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 8,
          "total_answer_tokens": 83532,
          "discarded_tail_tokens": 3532,
          "median_p_value": 0.9014858686691531,
          "median_log10_p_value": -0.04504107671430282,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 4,
          "total_answer_tokens": 83532,
          "discarded_tail_tokens": 3532,
          "median_p_value": 0.9906905219217452,
          "median_log10_p_value": -0.004061991945145472,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 2,
          "total_answer_tokens": 83532,
          "discarded_tail_tokens": 23532,
          "median_p_value": 0.9655320510589592,
          "median_log10_p_value": -0.015233305139883805,
          "status": "ok"
        }
      },
      "filtering": {
        "repetition_threshold": 0.5,
        "comparison": ">",
        "scope": "answer-internal adjacent token pairs; prompt excluded",
        "num_answers_before": 500,
        "num_answers_retained": 468,
        "num_answers_removed": 32,
        "fraction_answers_removed": 0.064,
        "total_answer_tokens_before": 108454,
        "total_answer_tokens_retained": 83532,
        "total_answer_tokens_removed": 24922,
        "removed_answer_ids": [
          "dolly-00423",
          "dolly-07923",
          "dolly-13565",
          "dolly-14859",
          "dolly-09058",
          "dolly-04949",
          "dolly-08574",
          "dolly-06227",
          "dolly-00143",
          "dolly-03638",
          "dolly-01162",
          "dolly-01028",
          "dolly-03726",
          "dolly-01979",
          "dolly-02725",
          "dolly-01118",
          "dolly-13610",
          "dolly-06824",
          "dolly-03231",
          "dolly-08607",
          "dolly-02069",
          "dolly-09062",
          "dolly-12001",
          "dolly-14069",
          "dolly-12273",
          "dolly-09816",
          "dolly-00278",
          "dolly-05355",
          "dolly-06970",
          "dolly-05634",
          "dolly-01356",
          "dolly-12236"
        ]
      }
    },
    "clean": {
      "aggregation": "ordinary_median",
      "num_answers": 412,
      "total_answer_tokens": 45882,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 45,
          "total_answer_tokens": 45882,
          "discarded_tail_tokens": 882,
          "median_p_value": 0.6360891449864364,
          "median_log10_p_value": -0.1964820156995508,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 22,
          "total_answer_tokens": 45882,
          "discarded_tail_tokens": 1882,
          "median_p_value": 0.7960378878131416,
          "median_log10_p_value": -0.09906626131183685,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 15,
          "total_answer_tokens": 45882,
          "discarded_tail_tokens": 882,
          "median_p_value": 0.7386263221105359,
          "median_log10_p_value": -0.13157521964243946,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 4,
          "total_answer_tokens": 45882,
          "discarded_tail_tokens": 5882,
          "median_p_value": 0.947596846602552,
          "median_log10_p_value": -0.0233763931850151,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 2,
          "total_answer_tokens": 45882,
          "discarded_tail_tokens": 5882,
          "median_p_value": 0.9783739864832501,
          "median_log10_p_value": -0.009495103065976066,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 1,
          "total_answer_tokens": 45882,
          "discarded_tail_tokens": 15882,
          "median_p_value": 0.9995678964162934,
          "median_log10_p_value": -0.00018770075802065225,
          "status": "ok"
        }
      },
      "filtering": {
        "repetition_threshold": 0.5,
        "comparison": ">",
        "scope": "answer-internal adjacent token pairs; prompt excluded",
        "num_answers_before": 500,
        "num_answers_retained": 412,
        "num_answers_removed": 88,
        "fraction_answers_removed": 0.176,
        "total_answer_tokens_before": 159765,
        "total_answer_tokens_retained": 45882,
        "total_answer_tokens_removed": 113883,
        "removed_answer_ids": [
          "dolly-00135",
          "dolly-12241",
          "dolly-07923",
          "dolly-07103",
          "dolly-05608",
          "dolly-07788",
          "dolly-11310",
          "dolly-02097",
          "dolly-03614",
          "dolly-13505",
          "dolly-02580",
          "dolly-08884",
          "dolly-12659",
          "dolly-00420",
          "dolly-11014",
          "dolly-08008",
          "dolly-02186",
          "dolly-00275",
          "dolly-08512",
          "dolly-14060",
          "dolly-01461",
          "dolly-02223",
          "dolly-04949",
          "dolly-08689",
          "dolly-08574",
          "dolly-08406",
          "dolly-04141",
          "dolly-03209",
          "dolly-06227",
          "dolly-11078",
          "dolly-09778",
          "dolly-04856",
          "dolly-13779",
          "dolly-06595",
          "dolly-08936",
          "dolly-09344",
          "dolly-05605",
          "dolly-08340",
          "dolly-04589",
          "dolly-04686",
          "dolly-14700",
          "dolly-03696",
          "dolly-03914",
          "dolly-11987",
          "dolly-01939",
          "dolly-05628",
          "dolly-13339",
          "dolly-08911",
          "dolly-03239",
          "dolly-13445",
          "dolly-02139",
          "dolly-14265",
          "dolly-13610",
          "dolly-07427",
          "dolly-09563",
          "dolly-02451",
          "dolly-13544",
          "dolly-06824",
          "dolly-05312",
          "dolly-10992",
          "dolly-06932",
          "dolly-08607",
          "dolly-05388",
          "dolly-11386",
          "dolly-02069",
          "dolly-09439",
          "dolly-00148",
          "dolly-08211",
          "dolly-12186",
          "dolly-03319",
          "dolly-07407",
          "dolly-10389",
          "dolly-03916",
          "dolly-08222",
          "dolly-14947",
          "dolly-03624",
          "dolly-09330",
          "dolly-11182",
          "dolly-02059",
          "dolly-02916",
          "dolly-09816",
          "dolly-05355",
          "dolly-06970",
          "dolly-05634",
          "dolly-02500",
          "dolly-11314",
          "dolly-13235",
          "dolly-04223"
        ]
      }
    }
  },
  "grouped_p_value_without_severe_repetition_method": "exclude whole answers whose answer-internal adjacent-token-pair repetition ratio (1 - unique pairs / all pairs) is strictly greater than 0.5; prompts excluded from repetition assessment; filter each label independently; retain original answer order, then concatenate teacher-tokenizer answer IDs without separators; exact disjoint blocks, first token context only; no token-pair deduplication within retained blocks; incomplete tail discarded; ordinary median of block p-values (mean of the middle two for even counts)",
  "per_group_p_value_without_severe_repetition_files": {
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.nonrepetitive_grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json"
  },
  "ppl": {
    "enabled": true,
    "schema": "saved-answer-reference-ppl-v1",
    "configuration": {
      "model_path": "/shared/public_models/Llama-3-8B",
      "device": "cuda",
      "dtype": "bfloat16",
      "generation_tokenizer": "/shared/public_models/Qwen2.5-0.5B",
      "max_length": null,
      "overflow": "error",
      "effective_max_length": 8192,
      "protocol": {
        "prompt": "source-generation-prompt; source chat template, not reference chat template",
        "boundary": "encode prompt and answer separately with add_special_tokens=False, then concatenate",
        "bos": "one reference BOS at start when defined; no extra EOS",
        "loss": "causal next-token NLL on all answer tokens, including the first; no prompt or padding loss",
        "aggregate": "exp(sum(answer NLL) / sum(scored answer tokens)); not mean per-answer PPL",
        "source_tokenizer_selection": "explicit override, otherwise row.model_path; fallback assumes the generation tokenizer matches that checkpoint",
        "legacy_prompt_limit": 2048,
        "weights_fingerprint": "weight filenames, sizes and mtime_ns; weight contents are not hashed"
      },
      "reference_assets": {
        "path": "/shared/public_models/Llama-3-8B",
        "assets": [
          {
            "name": "config.json",
            "size": 654,
            "sha256": "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441"
          },
          {
            "name": "generation_config.json",
            "size": 126,
            "sha256": "55550e95c40c53fb0ee3f960d6d2b25a46405c8f790e5c4bb02caf3e98f2b5d0"
          },
          {
            "name": "model.safetensors.index.json",
            "size": 23950,
            "sha256": "146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b"
          },
          {
            "name": "special_tokens_map.json",
            "size": 73,
            "sha256": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc"
          },
          {
            "name": "tokenizer.json",
            "size": 9085698,
            "sha256": "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"
          },
          {
            "name": "tokenizer_config.json",
            "size": 50566,
            "sha256": "690727b4fed286383df1c7ca5e805124cb70c6eb4529f807c7b2e60ff741da7e"
          }
        ],
        "weight_stats": [
          {
            "name": "model-00001-of-00004.safetensors",
            "size": 4976698672,
            "mtime_ns": 1736746522477644778
          },
          {
            "name": "model-00002-of-00004.safetensors",
            "size": 4999802720,
            "mtime_ns": 1736746656058650226
          },
          {
            "name": "model-00003-of-00004.safetensors",
            "size": 4915916176,
            "mtime_ns": 1736746768408654808
          },
          {
            "name": "model-00004-of-00004.safetensors",
            "size": 1168138808,
            "mtime_ns": 1736746796088655937
          }
        ],
        "weight_content_hashed": false
      },
      "software": {
        "python": "3.10.21",
        "torch": "2.6.0",
        "transformers": "4.51.3",
        "tokenizers": "0.21.4"
      }
    },
    "files": {
      "kgw": {
        "samples": 500,
        "valid_samples": 500,
        "skipped_empty_answers": 0,
        "complete": true,
        "nonfinite_samples": 0,
        "status": "ok",
        "total_nll": 95168.33474371955,
        "scored_tokens": 106233,
        "mean_nll": 0.8958453093080262,
        "token_weighted_ppl": 2.4494054198006663,
        "mean_answer_tokens": 212.466,
        "source_prompt_truncated_samples": 3,
        "reference_prompt_truncated_samples": 0,
        "generation_configurations": [
          {
            "configuration": {
              "temperature": 0.7,
              "top_p": 0.9,
              "max_new_tokens": 1536,
              "max_prompt_tokens": 2048,
              "kgw_enabled_during_generation": false
            },
            "samples": 500
          }
        ],
        "generation_seeds": {
          "recorded_samples": 500,
          "minimum": 42,
          "maximum": 541,
          "individual_values": "see per-sample immutable records"
        },
        "student_model_paths": [
          "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_randctrl_s42/hf_model"
        ],
        "generation_tokenizer_paths": [
          "/shared/public_models/Qwen2.5-0.5B"
        ],
        "median_per_answer_ppl": 2.8296954652670605,
        "median_samples": 500,
        "median_status": "ok",
        "without_severe_repetition": {
          "samples": 468,
          "valid_samples": 468,
          "skipped_empty_answers": 0,
          "complete": true,
          "nonfinite_samples": 0,
          "status": "ok",
          "total_nll": 86136.88738045096,
          "scored_tokens": 82476,
          "mean_nll": 1.044387305160907,
          "token_weighted_ppl": 2.8416569216406073,
          "mean_answer_tokens": 176.23076923076923,
          "source_prompt_truncated_samples": 2,
          "reference_prompt_truncated_samples": 0,
          "generation_configurations": [
            {
              "configuration": {
                "temperature": 0.7,
                "top_p": 0.9,
                "max_new_tokens": 1536,
                "max_prompt_tokens": 2048,
                "kgw_enabled_during_generation": false
              },
              "samples": 468
            }
          ],
          "generation_seeds": {
            "recorded_samples": 468,
            "minimum": 42,
            "maximum": 541,
            "individual_values": "see per-sample immutable records"
          },
          "student_model_paths": [
            "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_randctrl_s42/hf_model"
          ],
          "generation_tokenizer_paths": [
            "/shared/public_models/Qwen2.5-0.5B"
          ],
          "median_per_answer_ppl": 2.8883808177893804,
          "median_samples": 468,
          "median_status": "ok",
          "num_answers_before": 500,
          "num_answers_retained": 468,
          "num_answers_removed": 32,
          "fraction_answers_removed": 0.064,
          "repetition_threshold": 0.5,
          "comparison": ">",
          "scope": "answer-internal adjacent token pairs; prompt excluded",
          "removed_answer_ids": [
            "dolly-00423",
            "dolly-07923",
            "dolly-13565",
            "dolly-14859",
            "dolly-09058",
            "dolly-04949",
            "dolly-08574",
            "dolly-06227",
            "dolly-00143",
            "dolly-03638",
            "dolly-01162",
            "dolly-01028",
            "dolly-03726",
            "dolly-01979",
            "dolly-02725",
            "dolly-01118",
            "dolly-13610",
            "dolly-06824",
            "dolly-03231",
            "dolly-08607",
            "dolly-02069",
            "dolly-09062",
            "dolly-12001",
            "dolly-14069",
            "dolly-12273",
            "dolly-09816",
            "dolly-00278",
            "dolly-05355",
            "dolly-06970",
            "dolly-05634",
            "dolly-01356",
            "dolly-12236"
          ],
          "filtering_source_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.nonrepetitive_grouped_p_values.json",
          "filtering_source_sha256": "ee162c21b3d446c5fd292f12c4c658247872979b2f46aaec496e8aee8e1271c7",
          "filtering_tokenizer": {
            "path": "/shared/public_models/Qwen2.5-14B-Instruct",
            "files_sha256": {
              "config.json": "7362de7db90a1e57fe153e55094e6c2fb7d904a3705d34296ff7de84488235f4",
              "merges.txt": "0de0bc38a29ea38eef099b677fa1ff52edd181e573529af26c4cd2136e233777",
              "tokenizer.json": "47ec9be242d3ef39b9c97ac0a3f06c1752f061b234e295bc0a2842067a3fe4f9",
              "tokenizer_config.json": "fa2a40a9d8c8c4bb7f25ab726eb78ec9cbaaef96d1fa26f1d7f5615e886449a8",
              "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
            }
          }
        },
        "source_path": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.jsonl",
        "source_sha256": "ee162c21b3d446c5fd292f12c4c658247872979b2f46aaec496e8aee8e1271c7",
        "per_sample_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.ppl.8528adf16acbd7f580ef.jsonl",
        "cache_reused": false
      },
      "clean": {
        "samples": 500,
        "valid_samples": 500,
        "skipped_empty_answers": 0,
        "complete": true,
        "nonfinite_samples": 0,
        "status": "ok",
        "total_nll": 67054.72902449768,
        "scored_tokens": 156267,
        "mean_nll": 0.42910357928735865,
        "token_weighted_ppl": 1.5358801115260794,
        "mean_answer_tokens": 312.534,
        "source_prompt_truncated_samples": 3,
        "reference_prompt_truncated_samples": 0,
        "generation_configurations": [
          {
            "configuration": {
              "kgw_enabled_during_generation": false,
              "max_new_tokens": 1536,
              "max_prompt_tokens": 2048,
              "temperature": 0.7,
              "top_p": 0.9
            },
            "samples": 500
          }
        ],
        "generation_seeds": {
          "recorded_samples": 500,
          "minimum": 42,
          "maximum": 541,
          "individual_values": "see per-sample immutable records"
        },
        "student_model_paths": [
          "/shared/public_models/Qwen2.5-0.5B"
        ],
        "generation_tokenizer_paths": [
          "/shared/public_models/Qwen2.5-0.5B"
        ],
        "median_per_answer_ppl": 2.5576398946471928,
        "median_samples": 500,
        "median_status": "ok",
        "without_severe_repetition": {
          "samples": 412,
          "valid_samples": 412,
          "skipped_empty_answers": 0,
          "complete": true,
          "nonfinite_samples": 0,
          "status": "ok",
          "total_nll": 44868.67048177123,
          "scored_tokens": 45137,
          "mean_nll": 0.9940552203684612,
          "token_weighted_ppl": 2.702170179562856,
          "mean_answer_tokens": 109.55582524271844,
          "source_prompt_truncated_samples": 1,
          "reference_prompt_truncated_samples": 0,
          "generation_configurations": [
            {
              "configuration": {
                "kgw_enabled_during_generation": false,
                "max_new_tokens": 1536,
                "max_prompt_tokens": 2048,
                "temperature": 0.7,
                "top_p": 0.9
              },
              "samples": 412
            }
          ],
          "generation_seeds": {
            "recorded_samples": 412,
            "minimum": 42,
            "maximum": 541,
            "individual_values": "see per-sample immutable records"
          },
          "student_model_paths": [
            "/shared/public_models/Qwen2.5-0.5B"
          ],
          "generation_tokenizer_paths": [
            "/shared/public_models/Qwen2.5-0.5B"
          ],
          "median_per_answer_ppl": 2.8522532998790773,
          "median_samples": 412,
          "median_status": "ok",
          "num_answers_before": 500,
          "num_answers_retained": 412,
          "num_answers_removed": 88,
          "fraction_answers_removed": 0.176,
          "repetition_threshold": 0.5,
          "comparison": ">",
          "scope": "answer-internal adjacent token pairs; prompt excluded",
          "removed_answer_ids": [
            "dolly-00135",
            "dolly-12241",
            "dolly-07923",
            "dolly-07103",
            "dolly-05608",
            "dolly-07788",
            "dolly-11310",
            "dolly-02097",
            "dolly-03614",
            "dolly-13505",
            "dolly-02580",
            "dolly-08884",
            "dolly-12659",
            "dolly-00420",
            "dolly-11014",
            "dolly-08008",
            "dolly-02186",
            "dolly-00275",
            "dolly-08512",
            "dolly-14060",
            "dolly-01461",
            "dolly-02223",
            "dolly-04949",
            "dolly-08689",
            "dolly-08574",
            "dolly-08406",
            "dolly-04141",
            "dolly-03209",
            "dolly-06227",
            "dolly-11078",
            "dolly-09778",
            "dolly-04856",
            "dolly-13779",
            "dolly-06595",
            "dolly-08936",
            "dolly-09344",
            "dolly-05605",
            "dolly-08340",
            "dolly-04589",
            "dolly-04686",
            "dolly-14700",
            "dolly-03696",
            "dolly-03914",
            "dolly-11987",
            "dolly-01939",
            "dolly-05628",
            "dolly-13339",
            "dolly-08911",
            "dolly-03239",
            "dolly-13445",
            "dolly-02139",
            "dolly-14265",
            "dolly-13610",
            "dolly-07427",
            "dolly-09563",
            "dolly-02451",
            "dolly-13544",
            "dolly-06824",
            "dolly-05312",
            "dolly-10992",
            "dolly-06932",
            "dolly-08607",
            "dolly-05388",
            "dolly-11386",
            "dolly-02069",
            "dolly-09439",
            "dolly-00148",
            "dolly-08211",
            "dolly-12186",
            "dolly-03319",
            "dolly-07407",
            "dolly-10389",
            "dolly-03916",
            "dolly-08222",
            "dolly-14947",
            "dolly-03624",
            "dolly-09330",
            "dolly-11182",
            "dolly-02059",
            "dolly-02916",
            "dolly-09816",
            "dolly-05355",
            "dolly-06970",
            "dolly-05634",
            "dolly-02500",
            "dolly-11314",
            "dolly-13235",
            "dolly-04223"
          ],
          "filtering_source_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json",
          "filtering_source_sha256": "8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13",
          "filtering_tokenizer": {
            "path": "/shared/public_models/Qwen2.5-14B-Instruct",
            "files_sha256": {
              "config.json": "7362de7db90a1e57fe153e55094e6c2fb7d904a3705d34296ff7de84488235f4",
              "merges.txt": "0de0bc38a29ea38eef099b677fa1ff52edd181e573529af26c4cd2136e233777",
              "tokenizer.json": "47ec9be242d3ef39b9c97ac0a3f06c1752f061b234e295bc0a2842067a3fe4f9",
              "tokenizer_config.json": "fa2a40a9d8c8c4bb7f25ab726eb78ec9cbaaef96d1fa26f1d7f5615e886449a8",
              "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
            }
          }
        },
        "source_path": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
        "source_sha256": "8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13",
        "per_sample_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.ppl.203f1d622add23f93c12.jsonl",
        "cache_reused": true
      }
    }
  },
  "evaluated_at": "2026-12-10T19:05:33+08:00",
  "kgw_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_test.jsonl",
  "clean_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
  "history_document": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_randctrl_s42/dolly_quality/wd_11_matched_b8_k1_randctrl_s42_dolly_report.md"
}
```

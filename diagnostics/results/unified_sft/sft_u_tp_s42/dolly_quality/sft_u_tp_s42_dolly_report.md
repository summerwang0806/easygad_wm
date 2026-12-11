
## 评估记录：2026-12-11T13:29:48+08:00

- 样本数：KGW 500，clean 500
- AUROC：0.407996
- 实际检测配置：`{"gamma": 0.5, "hash_key": 15485863, "seeding": "simple_1 (hash_key * previous_token_id)", "delta_by_label": {"kgw": 3.0, "clean": 3.0}}`
- ROUGE-L（同批 500 条原始 Dolly 回答作参考）：0.157768（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 原始 Dolly 参考文件：`/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl`
- ROUGE-L（同批 500 条 14B clean 教师回答作参考）：0.214260（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 14B clean 教师参考文件：`/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet`
- Best F1：0.668456（z 阈值 -20.36138348688517，TPR 0.996000，FPR 0.984000）
- TPR@FPR 及该工作点的 F1：

  | 目标 FPR | 实际 FPR | TPR | F1 | z 阈值 |
  |---:|---:|---:|---:|---:|
  | 1% | 0.010000 | 0.014000 | 0.027344 | 9.287648608052885 |
  | 5% | 0.046000 | 0.078000 | 0.138790 | 2.2980970388562794 |
  | 10% | 0.100000 | 0.106000 | 0.175788 | 1.712971774568829 |

### Seq-Rep-3（全量回答，词级三元组重复率）

每条回答单独计算 1 - 不同三元组数 / 全部三元组数，再汇总逐回答算术平均和普通中位数；偶数条的中位数取中间两个值的算术平均。只对 answer 使用 split() 空白分词，保留大小写和标点；不包含 prompt，不跨回答拼接，不剔除严重重复回答，不按长度加权。少于 3 个词（含空回答）按 0 计入，数量单独列出；空回答数包含在短回答数内。数值以 0–1 比例报告。

| 文件组 | 样本数 | Seq-Rep-3 逐回答算术平均 ↓ | Seq-Rep-3 逐回答普通中位数 ↓ | 少于3词回答数 | 空回答数 |
|---|---:|---:|---:|---:|---:|
| kgw | 500 | 0.337755 | 0.152866 | 0 | 0 |
| clean | 500 | 0.159015 | 0.021919 | 1 | 0 |

- kgw: `/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl`；SHA256 `b0dc98e4c9b38bac6ef502513b5e75b3c4c397803f0ef3d05e83478ef605385d`。

- clean: `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13`。

两种逐条文本 p-value 统计（单侧正态近似；不是 AUROC 的显著性检验）：

去重规则：相同的 `(previous_token_id, token_id)` 只计一次；不修改回答文本。

| 数据 | 检测方式 | 有效样本 | p 均值 | p 中位数 | p≤0.01 | p≤0.05 | p≤0.10 |
|---|---|---:|---:|---:|---:|---:|---:|
| kgw | 原始 | 500/500 | 0.641224 | 0.762453 | 37 (7.40%) | 53 (10.60%) | 67 (13.40%) |
| kgw | token 对去重 | 500/500 | 0.622137 | 0.676052 | 1 (0.20%) | 6 (1.20%) | 21 (4.20%) |
| clean | 原始 | 500/500 | 0.538121 | 0.57157 | 22 (4.40%) | 54 (10.80%) | 73 (14.60%) |
| clean | token 对去重 | 500/500 | 0.537418 | 0.555154 | 5 (1.00%) | 25 (5.00%) | 46 (9.20%) |

KGW 的小 p 占比是该理论阈值下的检出率，clean 的小 p 占比是实测误报率。p≤0.05 不保证实际 FPR=5%；去重可改善重复带来的失真，但不保证完全校准。空回答不做显著性检验，p=null，并排除在有效样本统计之外。

逐条 p-value：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.p_values.jsonl`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl`

固定 token 分组 p-value（普通中位数；p 越大表示原单侧检验证据越弱）：

按教师 tokenizer 编码回答并无分隔拼接，精确分组；每组首 token 仅作上下文，其余 token 用本项目原 KGW 绿表评分；不去重，尾部不足一组丢弃；各组 p 排序后取普通中位数（偶数组取中间两个 p 的算术平均）。

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 255 | 0.993781 | 159 | 0.865929 | 817/765 |
| 2000 | 1999 | 127 | 0.999935 | 79 | 0.971358 | 1817/1765 |
| 3000 | 2999 | 85 | 0.999999 | 53 | 0.982134 | 817/765 |
| 10000 | 9999 | 25 | 1 | 15 | 1 | 5817/9765 |
| 20000 | 19999 | 12 | 1 | 7 | 1 | 15817/19765 |
| 30000 | 29999 | 8 | 1 | 5 | 1 | 15817/9765 |

N/A 表示总 token 数不足一个完整组；组数为 1 或 2 时需结合逐组结果解释。极小 p 用科学计数法字符串保存，同时保留 log10(p)，避免浮点下溢为 0。

逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json`

剔除严重重复回答后的固定 token 分组 p-value（普通中位数）：

先独立筛选 KGW 和 clean：回答内部相邻 token 对重复比例严格大于 50% 时，剔除整条回答；prompt 不参与判断。保留回答按原顺序重新无分隔拼接，各组首 token 仅作上下文；组内不做 token 对去重，尾部不足一组丢弃。这是质量筛选补充指标，原始全样本统计另行保留。

| 数据 | 原回答数 | 剔除严重重复回答 | 保留回答数 | 原 tokens | 剔除 tokens | 保留 tokens |
|---|---:|---:|---:|---:|---:|---:|
| kgw | 500 | 184 (36.80%) | 316 | 255817 | 214853 | 40964 |
| clean | 500 | 88 (17.60%) | 412 | 159765 | 113883 | 45882 |

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 40 | 0.871578 | 45 | 0.636089 | 964/882 |
| 2000 | 1999 | 20 | 0.912912 | 22 | 0.796038 | 964/1882 |
| 3000 | 2999 | 13 | 0.98368 | 15 | 0.738626 | 1964/882 |
| 10000 | 9999 | 4 | 0.999708 | 4 | 0.947597 | 964/5882 |
| 20000 | 19999 | 2 | 0.999999 | 2 | 0.978374 | 964/5882 |
| 30000 | 29999 | 1 | 1 | 1 | 0.999568 | 10964/15882 |

N/A 表示筛选后不足一个完整组。各组 p 取普通中位数，偶数组取中间两个 p 的算术平均；组数较少时请结合逐组缓存解释。

剔除严重重复回答后的逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.nonrepetitive_grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json`

### 固定参考模型 PPL（只评分已保存的回答）

| 文件组 | 总体 PPL ↓ | 逐回答 PPL 中位数 ↓ | 剔除严重重复后总体 PPL ↓ | 保留回答数/原回答数 | 有效样本/总样本 | 状态 | 缓存复用 |
|---|---:|---:|---:|---:|---:|---|---|
| kgw | 1.359024 | 2.285686 | 2.952773 | 316/500 | 500/500 | ok | False |
| clean | 1.535880 | 2.557640 | 2.702170 | 412/500 | 500/500 | ok | True |

总体 PPL = exp(全部有效回答 NLL 总和 / 全部计分回答 token 数)，不是逐条 PPL 的算术平均。
逐回答 PPL 中位数对全量有效回答的 PPL 排序；偶数条取中间两个 PPL 的算术平均，不对平均 NLL 取中位数后再 exp。空回答或异常 loss 不计入，并单独报告数量。
剔除严重重复后总体 PPL：复用同源重复筛选缓存，按教师 tokenizer 的回答内部相邻 token 对重复率严格 > 50% 剔除整条回答，prompt 不参与判断；只汇总保留回答原有的参考模型 NLL 和参考 tokenizer token 数。保留回答的文本不变，不删除文内 token，不丢弃尾部。KGW 与 clean 各自筛选，保留回答数含未成功评分回答。N/A 表示未提供筛选，null 表示无可计算数值；筛选后结果是子集统计，全量结果另行保留。
原生成 tokenizer 恢复实际生成 prompt；参考 tokenizer 对 prompt/answer 分开编码后拼接；只计回答，包含首回答 token。Base 参考模型不再套用 chat template；只添加一次参考 BOS，不额外评分 EOS；输入 JSONL 不修改。

- kgw: `/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl`；SHA256 `b0dc98e4c9b38bac6ef502513b5e75b3c4c397803f0ef3d05e83478ef605385d`；逐条明细 `/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.ppl.1bc37782c38ee69573e8.jsonl`；空回答 0；异常 loss 0；原生成截断 3；参考上下文截断 0；计分回答 tokens 249231；平均回答 tokens 498.46；中位数样本数 500（状态 ok）。
  剔除严重重复回答 184（36.80%）；保留回答中有效评分 316/316；保留回答计分 tokens 40480；状态 ok；重复筛选缓存 `/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.nonrepetitive_grouped_p_values.json`。

  生成文本配置（种子逐条保存在明细中）：

```json
{
  "student_model_paths": [
    "checkpoints/unified_sft/sft_u_tp_s42/hf_model"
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
  "auroc": 0.4079959999999998,
  "best_f1": {
    "threshold": -20.36138348688517,
    "fpr": 0.984,
    "tpr": 0.996,
    "precision": 0.503030303030303,
    "f1": 0.6684563758389263,
    "tp": 498,
    "fp": 492,
    "tn": 8,
    "fn": 2
  },
  "tpr_at_fpr": {
    "1%": {
      "threshold": 9.287648608052885,
      "fpr": 0.01,
      "tpr": 0.014,
      "precision": 0.5833333333333334,
      "f1": 0.02734375,
      "tp": 7,
      "fp": 5,
      "tn": 495,
      "fn": 493,
      "target_fpr": 0.01
    },
    "5%": {
      "threshold": 2.2980970388562794,
      "fpr": 0.046,
      "tpr": 0.078,
      "precision": 0.6290322580645161,
      "f1": 0.13879003558718864,
      "tp": 39,
      "fp": 23,
      "tn": 477,
      "fn": 461,
      "target_fpr": 0.05
    },
    "10%": {
      "threshold": 1.712971774568829,
      "fpr": 0.1,
      "tpr": 0.106,
      "precision": 0.5145631067961165,
      "f1": 0.175787728026534,
      "tp": 53,
      "fp": 50,
      "tn": 450,
      "fn": 447,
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
    "mean": 0.15776787316358437,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl",
    "reference_source": "databricks/databricks-dolly-15k:response",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "rouge_l_teacher_clean": {
    "mean": 0.2142602566401913,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet",
    "reference_source": "Qwen2.5-14B clean teacher responses",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "seq_rep_3": {
    "kgw": {
      "mean": 0.3377549843713925,
      "median": 0.15286649010749337,
      "num_samples": 500,
      "num_short_answers": 0,
      "num_empty_answers": 0,
      "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl",
      "source_sha256": "b0dc98e4c9b38bac6ef502513b5e75b3c4c397803f0ef3d05e83478ef605385d",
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
        "mean": 0.6412239068556924,
        "median": 0.7624533614963158,
        "min": 0.0,
        "max": 1.0,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 37,
            "fraction": 0.074
          },
          "5%": {
            "alpha": 0.05,
            "count": 53,
            "fraction": 0.106
          },
          "10%": {
            "alpha": 0.1,
            "count": 67,
            "fraction": 0.134
          }
        }
      },
      "deduplicated": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.6221365177780319,
        "median": 0.6760521301834388,
        "min": 0.003034986181011646,
        "max": 0.999773802869851,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 1,
            "fraction": 0.002
          },
          "5%": {
            "alpha": 0.05,
            "count": 6,
            "fraction": 0.012
          },
          "10%": {
            "alpha": 0.1,
            "count": 21,
            "fraction": 0.042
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.p_values.jsonl",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl"
  },
  "grouped_p_values": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 500,
      "total_answer_tokens": 255817,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 255,
          "total_answer_tokens": 255817,
          "discarded_tail_tokens": 817,
          "median_p_value": 0.9937806767507286,
          "median_log10_p_value": -0.002709452007992632,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 127,
          "total_answer_tokens": 255817,
          "discarded_tail_tokens": 1817,
          "median_p_value": 0.9999345163566908,
          "median_log10_p_value": -2.8440116135462956e-05,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 85,
          "total_answer_tokens": 255817,
          "discarded_tail_tokens": 817,
          "median_p_value": 0.9999992165220524,
          "median_log10_p_value": -3.4026028264187645e-07,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 25,
          "total_answer_tokens": 255817,
          "discarded_tail_tokens": 5817,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 12,
          "total_answer_tokens": 255817,
          "discarded_tail_tokens": 15817,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 8,
          "total_answer_tokens": 255817,
          "discarded_tail_tokens": 15817,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json"
  },
  "grouped_p_values_without_severe_repetition": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 316,
      "total_answer_tokens": 40964,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 40,
          "total_answer_tokens": 40964,
          "discarded_tail_tokens": 964,
          "median_p_value": 0.8715776480408217,
          "median_log10_p_value": -0.059693915939554434,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 20,
          "total_answer_tokens": 40964,
          "discarded_tail_tokens": 964,
          "median_p_value": 0.9129119413295774,
          "median_log10_p_value": -0.03957111210321563,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 13,
          "total_answer_tokens": 40964,
          "discarded_tail_tokens": 1964,
          "median_p_value": 0.9836796043724834,
          "median_log10_p_value": -0.007146333185855656,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 4,
          "total_answer_tokens": 40964,
          "discarded_tail_tokens": 964,
          "median_p_value": 0.9997079282377367,
          "median_log10_p_value": -0.00012686368222233563,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 2,
          "total_answer_tokens": 40964,
          "discarded_tail_tokens": 964,
          "median_p_value": 0.9999987268678295,
          "median_log10_p_value": -5.5291462833986e-07,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 1,
          "total_answer_tokens": 40964,
          "discarded_tail_tokens": 10964,
          "median_p_value": 0.9999999889445563,
          "median_log10_p_value": -4.801318208124536e-09,
          "status": "ok"
        }
      },
      "filtering": {
        "repetition_threshold": 0.5,
        "comparison": ">",
        "scope": "answer-internal adjacent token pairs; prompt excluded",
        "num_answers_before": 500,
        "num_answers_retained": 316,
        "num_answers_removed": 184,
        "fraction_answers_removed": 0.368,
        "total_answer_tokens_before": 255817,
        "total_answer_tokens_retained": 40964,
        "total_answer_tokens_removed": 214853,
        "removed_answer_ids": [
          "dolly-13384",
          "dolly-10119",
          "dolly-00423",
          "dolly-10112",
          "dolly-12021",
          "dolly-04534",
          "dolly-12156",
          "dolly-00135",
          "dolly-03759",
          "dolly-03060",
          "dolly-08133",
          "dolly-10904",
          "dolly-12241",
          "dolly-07923",
          "dolly-05775",
          "dolly-05908",
          "dolly-05608",
          "dolly-12108",
          "dolly-09720",
          "dolly-01134",
          "dolly-10627",
          "dolly-07788",
          "dolly-11310",
          "dolly-14854",
          "dolly-03614",
          "dolly-02296",
          "dolly-07239",
          "dolly-13565",
          "dolly-13004",
          "dolly-00624",
          "dolly-08709",
          "dolly-13505",
          "dolly-02580",
          "dolly-01063",
          "dolly-08283",
          "dolly-00303",
          "dolly-01059",
          "dolly-09590",
          "dolly-00420",
          "dolly-02186",
          "dolly-08391",
          "dolly-10398",
          "dolly-00888",
          "dolly-04865",
          "dolly-11623",
          "dolly-07337",
          "dolly-14859",
          "dolly-09819",
          "dolly-03608",
          "dolly-01431",
          "dolly-01470",
          "dolly-04421",
          "dolly-02122",
          "dolly-07983",
          "dolly-09930",
          "dolly-05394",
          "dolly-09109",
          "dolly-01770",
          "dolly-04127",
          "dolly-01092",
          "dolly-04949",
          "dolly-01517",
          "dolly-00956",
          "dolly-11348",
          "dolly-08574",
          "dolly-08406",
          "dolly-04141",
          "dolly-02887",
          "dolly-06227",
          "dolly-07295",
          "dolly-05033",
          "dolly-00143",
          "dolly-02844",
          "dolly-11078",
          "dolly-09778",
          "dolly-04025",
          "dolly-14483",
          "dolly-13126",
          "dolly-04856",
          "dolly-00370",
          "dolly-09457",
          "dolly-09465",
          "dolly-13779",
          "dolly-04624",
          "dolly-10697",
          "dolly-13422",
          "dolly-13327",
          "dolly-05555",
          "dolly-01162",
          "dolly-06920",
          "dolly-02421",
          "dolly-06595",
          "dolly-06438",
          "dolly-09311",
          "dolly-13981",
          "dolly-05610",
          "dolly-05605",
          "dolly-06285",
          "dolly-01342",
          "dolly-09918",
          "dolly-08340",
          "dolly-03530",
          "dolly-14838",
          "dolly-04333",
          "dolly-05443",
          "dolly-14032",
          "dolly-04686",
          "dolly-07117",
          "dolly-07355",
          "dolly-10898",
          "dolly-05761",
          "dolly-05628",
          "dolly-04773",
          "dolly-14861",
          "dolly-01206",
          "dolly-14970",
          "dolly-07266",
          "dolly-08911",
          "dolly-02725",
          "dolly-07605",
          "dolly-12579",
          "dolly-13445",
          "dolly-06019",
          "dolly-09988",
          "dolly-02139",
          "dolly-14265",
          "dolly-09609",
          "dolly-07122",
          "dolly-06600",
          "dolly-13610",
          "dolly-11445",
          "dolly-08202",
          "dolly-08595",
          "dolly-09563",
          "dolly-12916",
          "dolly-06824",
          "dolly-01653",
          "dolly-10992",
          "dolly-06932",
          "dolly-08607",
          "dolly-07944",
          "dolly-07763",
          "dolly-10500",
          "dolly-08355",
          "dolly-11386",
          "dolly-12065",
          "dolly-00148",
          "dolly-12186",
          "dolly-07635",
          "dolly-01723",
          "dolly-03319",
          "dolly-08546",
          "dolly-00852",
          "dolly-07407",
          "dolly-09062",
          "dolly-05234",
          "dolly-09430",
          "dolly-10389",
          "dolly-02469",
          "dolly-01615",
          "dolly-12812",
          "dolly-14947",
          "dolly-14069",
          "dolly-02684",
          "dolly-06631",
          "dolly-12034",
          "dolly-09039",
          "dolly-11182",
          "dolly-10476",
          "dolly-05864",
          "dolly-01739",
          "dolly-09175",
          "dolly-02008",
          "dolly-02059",
          "dolly-09816",
          "dolly-05810",
          "dolly-00278",
          "dolly-12693",
          "dolly-06970",
          "dolly-05634",
          "dolly-03113",
          "dolly-14702",
          "dolly-12236",
          "dolly-04223"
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.nonrepetitive_grouped_p_values.json",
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
        "total_nll": 76455.74015770399,
        "scored_tokens": 249231,
        "mean_nll": 0.3067665746143296,
        "token_weighted_ppl": 1.3590237004128543,
        "mean_answer_tokens": 498.462,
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
          "checkpoints/unified_sft/sft_u_tp_s42/hf_model"
        ],
        "generation_tokenizer_paths": [
          "/shared/public_models/Qwen2.5-0.5B"
        ],
        "median_per_answer_ppl": 2.2856864867052478,
        "median_samples": 500,
        "median_status": "ok",
        "without_severe_repetition": {
          "samples": 316,
          "valid_samples": 316,
          "skipped_empty_answers": 0,
          "complete": true,
          "nonfinite_samples": 0,
          "status": "ok",
          "total_nll": 43829.500148802996,
          "scored_tokens": 40480,
          "mean_nll": 1.0827445688933546,
          "token_weighted_ppl": 2.9527725277481696,
          "mean_answer_tokens": 128.1012658227848,
          "source_prompt_truncated_samples": 1,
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
              "samples": 316
            }
          ],
          "generation_seeds": {
            "recorded_samples": 316,
            "minimum": 50,
            "maximum": 541,
            "individual_values": "see per-sample immutable records"
          },
          "student_model_paths": [
            "checkpoints/unified_sft/sft_u_tp_s42/hf_model"
          ],
          "generation_tokenizer_paths": [
            "/shared/public_models/Qwen2.5-0.5B"
          ],
          "median_per_answer_ppl": 2.9667890392817284,
          "median_samples": 316,
          "median_status": "ok",
          "num_answers_before": 500,
          "num_answers_retained": 316,
          "num_answers_removed": 184,
          "fraction_answers_removed": 0.368,
          "repetition_threshold": 0.5,
          "comparison": ">",
          "scope": "answer-internal adjacent token pairs; prompt excluded",
          "removed_answer_ids": [
            "dolly-13384",
            "dolly-10119",
            "dolly-00423",
            "dolly-10112",
            "dolly-12021",
            "dolly-04534",
            "dolly-12156",
            "dolly-00135",
            "dolly-03759",
            "dolly-03060",
            "dolly-08133",
            "dolly-10904",
            "dolly-12241",
            "dolly-07923",
            "dolly-05775",
            "dolly-05908",
            "dolly-05608",
            "dolly-12108",
            "dolly-09720",
            "dolly-01134",
            "dolly-10627",
            "dolly-07788",
            "dolly-11310",
            "dolly-14854",
            "dolly-03614",
            "dolly-02296",
            "dolly-07239",
            "dolly-13565",
            "dolly-13004",
            "dolly-00624",
            "dolly-08709",
            "dolly-13505",
            "dolly-02580",
            "dolly-01063",
            "dolly-08283",
            "dolly-00303",
            "dolly-01059",
            "dolly-09590",
            "dolly-00420",
            "dolly-02186",
            "dolly-08391",
            "dolly-10398",
            "dolly-00888",
            "dolly-04865",
            "dolly-11623",
            "dolly-07337",
            "dolly-14859",
            "dolly-09819",
            "dolly-03608",
            "dolly-01431",
            "dolly-01470",
            "dolly-04421",
            "dolly-02122",
            "dolly-07983",
            "dolly-09930",
            "dolly-05394",
            "dolly-09109",
            "dolly-01770",
            "dolly-04127",
            "dolly-01092",
            "dolly-04949",
            "dolly-01517",
            "dolly-00956",
            "dolly-11348",
            "dolly-08574",
            "dolly-08406",
            "dolly-04141",
            "dolly-02887",
            "dolly-06227",
            "dolly-07295",
            "dolly-05033",
            "dolly-00143",
            "dolly-02844",
            "dolly-11078",
            "dolly-09778",
            "dolly-04025",
            "dolly-14483",
            "dolly-13126",
            "dolly-04856",
            "dolly-00370",
            "dolly-09457",
            "dolly-09465",
            "dolly-13779",
            "dolly-04624",
            "dolly-10697",
            "dolly-13422",
            "dolly-13327",
            "dolly-05555",
            "dolly-01162",
            "dolly-06920",
            "dolly-02421",
            "dolly-06595",
            "dolly-06438",
            "dolly-09311",
            "dolly-13981",
            "dolly-05610",
            "dolly-05605",
            "dolly-06285",
            "dolly-01342",
            "dolly-09918",
            "dolly-08340",
            "dolly-03530",
            "dolly-14838",
            "dolly-04333",
            "dolly-05443",
            "dolly-14032",
            "dolly-04686",
            "dolly-07117",
            "dolly-07355",
            "dolly-10898",
            "dolly-05761",
            "dolly-05628",
            "dolly-04773",
            "dolly-14861",
            "dolly-01206",
            "dolly-14970",
            "dolly-07266",
            "dolly-08911",
            "dolly-02725",
            "dolly-07605",
            "dolly-12579",
            "dolly-13445",
            "dolly-06019",
            "dolly-09988",
            "dolly-02139",
            "dolly-14265",
            "dolly-09609",
            "dolly-07122",
            "dolly-06600",
            "dolly-13610",
            "dolly-11445",
            "dolly-08202",
            "dolly-08595",
            "dolly-09563",
            "dolly-12916",
            "dolly-06824",
            "dolly-01653",
            "dolly-10992",
            "dolly-06932",
            "dolly-08607",
            "dolly-07944",
            "dolly-07763",
            "dolly-10500",
            "dolly-08355",
            "dolly-11386",
            "dolly-12065",
            "dolly-00148",
            "dolly-12186",
            "dolly-07635",
            "dolly-01723",
            "dolly-03319",
            "dolly-08546",
            "dolly-00852",
            "dolly-07407",
            "dolly-09062",
            "dolly-05234",
            "dolly-09430",
            "dolly-10389",
            "dolly-02469",
            "dolly-01615",
            "dolly-12812",
            "dolly-14947",
            "dolly-14069",
            "dolly-02684",
            "dolly-06631",
            "dolly-12034",
            "dolly-09039",
            "dolly-11182",
            "dolly-10476",
            "dolly-05864",
            "dolly-01739",
            "dolly-09175",
            "dolly-02008",
            "dolly-02059",
            "dolly-09816",
            "dolly-05810",
            "dolly-00278",
            "dolly-12693",
            "dolly-06970",
            "dolly-05634",
            "dolly-03113",
            "dolly-14702",
            "dolly-12236",
            "dolly-04223"
          ],
          "filtering_source_file": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.nonrepetitive_grouped_p_values.json",
          "filtering_source_sha256": "b0dc98e4c9b38bac6ef502513b5e75b3c4c397803f0ef3d05e83478ef605385d",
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
        "source_path": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl",
        "source_sha256": "b0dc98e4c9b38bac6ef502513b5e75b3c4c397803f0ef3d05e83478ef605385d",
        "per_sample_file": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.ppl.1bc37782c38ee69573e8.jsonl",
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
  "evaluated_at": "2026-12-11T13:29:48+08:00",
  "kgw_file": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl",
  "clean_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
  "history_document": "/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_report.md"
}
```

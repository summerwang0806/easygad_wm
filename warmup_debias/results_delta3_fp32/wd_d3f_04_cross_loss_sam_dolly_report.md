
## 评估记录：2026-11-30T11:22:58+08:00

- 样本数：KGW 500，clean 500
- AUROC：0.656382
- 实际检测配置：`{"gamma": 0.5, "hash_key": 15485863, "seeding": "simple_1 (hash_key * previous_token_id)", "delta_by_label": {"kgw": 3.0, "clean": 3.0}}`
- ROUGE-L（同批 500 条原始 Dolly 回答作参考）：0.226319（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 原始 Dolly 参考文件：`/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl`
- ROUGE-L（同批 500 条 14B clean 教师回答作参考）：0.321576（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 14B clean 教师参考文件：`/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet`
- Best F1：0.685962（z 阈值 -1.539600717839002，TPR 0.948000，FPR 0.816000）
- TPR@FPR 及该工作点的 F1：

  | 目标 FPR | 实际 FPR | TPR | F1 | z 阈值 |
  |---:|---:|---:|---:|---:|
  | 1% | 0.010000 | 0.008000 | 0.015717 | 10.206207261596576 |
  | 5% | 0.048000 | 0.184000 | 0.298701 | 2.2453655975512468 |
  | 10% | 0.100000 | 0.258000 | 0.379971 | 1.7143039171889263 |

### Seq-Rep-3（全量回答，词级三元组重复率）

每条回答单独计算 1 - 不同三元组数 / 全部三元组数，再汇总逐回答算术平均和普通中位数；偶数条的中位数取中间两个值的算术平均。只对 answer 使用 split() 空白分词，保留大小写和标点；不包含 prompt，不跨回答拼接，不剔除严重重复回答，不按长度加权。少于 3 个词（含空回答）按 0 计入，数量单独列出；空回答数包含在短回答数内。数值以 0–1 比例报告。

| 文件组 | 样本数 | Seq-Rep-3 逐回答算术平均 ↓ | Seq-Rep-3 逐回答普通中位数 ↓ | 少于3词回答数 | 空回答数 |
|---|---:|---:|---:|---:|---:|
| kgw | 500 | 0.115636 | 0.039891 | 0 | 0 |
| clean | 500 | 0.159015 | 0.021919 | 1 | 0 |

- kgw: `/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.jsonl`；SHA256 `e69410ce2fd617cfc7551d62d327c810312417098bad10be36f715353df1830a`。

- clean: `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `747b0aea22cd9f1d91a7a6e6b711f4ee3b99f7701a0d15a5eba1f7e3b16d6240`。

两种逐条文本 p-value 统计（单侧正态近似；不是 AUROC 的显著性检验）：

去重规则：相同的 `(previous_token_id, token_id)` 只计一次；不修改回答文本。

| 数据 | 检测方式 | 有效样本 | p 均值 | p 中位数 | p≤0.01 | p≤0.05 | p≤0.10 |
|---|---|---:|---:|---:|---:|---:|---:|
| kgw | 原始 | 500/500 | 0.358599 | 0.263061 | 83 (16.60%) | 135 (27.00%) | 178 (35.60%) |
| kgw | token 对去重 | 500/500 | 0.367243 | 0.324188 | 22 (4.40%) | 70 (14.00%) | 119 (23.80%) |
| clean | 原始 | 500/500 | 0.538121 | 0.57157 | 22 (4.40%) | 54 (10.80%) | 73 (14.60%) |
| clean | token 对去重 | 500/500 | 0.537418 | 0.555154 | 5 (1.00%) | 25 (5.00%) | 46 (9.20%) |

KGW 的小 p 占比是该理论阈值下的检出率，clean 的小 p 占比是实测误报率。p≤0.05 不保证实际 FPR=5%；去重可改善重复带来的失真，但不保证完全校准。空回答不做显著性检验，p=null，并排除在有效样本统计之外。

逐条 p-value：`/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.p_values.jsonl`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl`

固定 token 分组 p-value（普通中位数；p 越大表示原单侧检验证据越弱）：

按教师 tokenizer 编码回答并无分隔拼接，精确分组；每组首 token 仅作上下文，其余 token 用本项目原 KGW 绿表评分；不去重，尾部不足一组丢弃；各组 p 排序后取普通中位数（偶数组取中间两个 p 的算术平均）。

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 115 | 0.0409187 | 159 | 0.865929 | 116/765 |
| 2000 | 1999 | 57 | 0.00443722 | 79 | 0.971358 | 1116/1765 |
| 3000 | 2999 | 38 | 0.00164141 | 53 | 0.982134 | 1116/765 |
| 10000 | 9999 | 11 | 1.59863e-08 | 15 | 1 | 5116/9765 |
| 20000 | 19999 | 5 | 2.75984e-22 | 7 | 1 | 15116/19765 |
| 30000 | 29999 | 3 | 6.97002e-31 | 5 | 1 | 25116/9765 |

N/A 表示总 token 数不足一个完整组；组数为 1 或 2 时需结合逐组结果解释。极小 p 用科学计数法字符串保存，同时保留 log10(p)，避免浮点下溢为 0。

逐组 p-value 缓存：`/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json`

剔除严重重复回答后的固定 token 分组 p-value（普通中位数）：

先独立筛选 KGW 和 clean：回答内部相邻 token 对重复比例严格大于 50% 时，剔除整条回答；prompt 不参与判断。保留回答按原顺序重新无分隔拼接，各组首 token 仅作上下文；组内不做 token 对去重，尾部不足一组丢弃。这是质量筛选补充指标，原始全样本统计另行保留。

| 数据 | 原回答数 | 剔除严重重复回答 | 保留回答数 | 原 tokens | 剔除 tokens | 保留 tokens |
|---|---:|---:|---:|---:|---:|---:|
| kgw | 500 | 59 (11.80%) | 441 | 115116 | 41243 | 73873 |
| clean | 500 | 88 (17.60%) | 412 | 159765 | 113883 | 45882 |

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 73 | 0.0198667 | 45 | 0.636089 | 873/882 |
| 2000 | 1999 | 36 | 0.00277946 | 22 | 0.796038 | 1873/1882 |
| 3000 | 2999 | 24 | 0.000113012 | 15 | 0.738626 | 1873/882 |
| 10000 | 9999 | 7 | 2.51022e-11 | 4 | 0.947597 | 3873/5882 |
| 20000 | 19999 | 3 | 1.58822e-22 | 2 | 0.978374 | 13873/5882 |
| 30000 | 29999 | 2 | 2.63469e-28 | 1 | 0.999568 | 13873/15882 |

N/A 表示筛选后不足一个完整组。各组 p 取普通中位数，偶数组取中间两个 p 的算术平均；组数较少时请结合逐组缓存解释。

剔除严重重复回答后的逐组 p-value 缓存：`/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.nonrepetitive_grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json`

完整指标（JSON）：

```json
{
  "positive_class": "kgw",
  "score": "z_score (higher means more likely watermarked)",
  "num_kgw": 500,
  "num_clean": 500,
  "auroc": 0.6563820000000006,
  "best_f1": {
    "threshold": -1.539600717839002,
    "fpr": 0.816,
    "tpr": 0.948,
    "precision": 0.5374149659863946,
    "f1": 0.6859623733719249,
    "tp": 474,
    "fp": 408,
    "tn": 92,
    "fn": 26
  },
  "tpr_at_fpr": {
    "1%": {
      "threshold": 10.206207261596576,
      "fpr": 0.01,
      "tpr": 0.008,
      "precision": 0.4444444444444444,
      "f1": 0.015717092337917484,
      "tp": 4,
      "fp": 5,
      "tn": 495,
      "fn": 496,
      "target_fpr": 0.01
    },
    "5%": {
      "threshold": 2.2453655975512468,
      "fpr": 0.048,
      "tpr": 0.184,
      "precision": 0.7931034482758621,
      "f1": 0.29870129870129875,
      "tp": 92,
      "fp": 24,
      "tn": 476,
      "fn": 408,
      "target_fpr": 0.05
    },
    "10%": {
      "threshold": 1.7143039171889263,
      "fpr": 0.1,
      "tpr": 0.258,
      "precision": 0.7206703910614525,
      "f1": 0.37997054491899857,
      "tp": 129,
      "fp": 50,
      "tn": 450,
      "fn": 371,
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
    "mean": 0.2263192023503968,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl",
    "reference_source": "databricks/databricks-dolly-15k:response",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "rouge_l_teacher_clean": {
    "mean": 0.3215761445337971,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet",
    "reference_source": "Qwen2.5-14B clean teacher responses",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "seq_rep_3": {
    "kgw": {
      "mean": 0.11563592026340885,
      "median": 0.03989126591230552,
      "num_samples": 500,
      "num_short_answers": 0,
      "num_empty_answers": 0,
      "evaluated_file": "/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.jsonl",
      "source_sha256": "e69410ce2fd617cfc7551d62d327c810312417098bad10be36f715353df1830a",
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
      "source_sha256": "747b0aea22cd9f1d91a7a6e6b711f4ee3b99f7701a0d15a5eba1f7e3b16d6240",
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
        "mean": 0.358598521101837,
        "median": 0.2630612206016958,
        "min": 6.719299427668745e-69,
        "max": 1.0,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 83,
            "fraction": 0.166
          },
          "5%": {
            "alpha": 0.05,
            "count": 135,
            "fraction": 0.27
          },
          "10%": {
            "alpha": 0.1,
            "count": 178,
            "fraction": 0.356
          }
        }
      },
      "deduplicated": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.3672430636916734,
        "median": 0.32418776702881874,
        "min": 0.0008725593497644525,
        "max": 0.9932226669675922,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 22,
            "fraction": 0.044
          },
          "5%": {
            "alpha": 0.05,
            "count": 70,
            "fraction": 0.14
          },
          "10%": {
            "alpha": 0.1,
            "count": 119,
            "fraction": 0.238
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
    "kgw": "/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.p_values.jsonl",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl"
  },
  "grouped_p_values": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 500,
      "total_answer_tokens": 115116,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 115,
          "total_answer_tokens": 115116,
          "discarded_tail_tokens": 116,
          "median_p_value": 0.04091871190118828,
          "median_log10_p_value": -1.388078046098954,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 57,
          "total_answer_tokens": 115116,
          "discarded_tail_tokens": 1116,
          "median_p_value": 0.004437216746104108,
          "median_log10_p_value": -2.3528893566479003,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 38,
          "total_answer_tokens": 115116,
          "discarded_tail_tokens": 1116,
          "median_p_value": 0.0016414085920525654,
          "median_log10_p_value": -2.784783297566086,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 11,
          "total_answer_tokens": 115116,
          "discarded_tail_tokens": 5116,
          "median_p_value": 1.5986319236178565e-08,
          "median_log10_p_value": -7.796251518707161,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 5,
          "total_answer_tokens": 115116,
          "discarded_tail_tokens": 15116,
          "median_p_value": 2.759837707682914e-22,
          "median_log10_p_value": -21.559116455880467,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 3,
          "total_answer_tokens": 115116,
          "discarded_tail_tokens": 25116,
          "median_p_value": 6.970020015290508e-31,
          "median_log10_p_value": -30.156765974768884,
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
    "kgw": "/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json"
  },
  "grouped_p_values_without_severe_repetition": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 441,
      "total_answer_tokens": 73873,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 73,
          "total_answer_tokens": 73873,
          "discarded_tail_tokens": 873,
          "median_p_value": 0.01986674028190904,
          "median_log10_p_value": -1.7018733857193096,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 36,
          "total_answer_tokens": 73873,
          "discarded_tail_tokens": 1873,
          "median_p_value": 0.0027794575005688766,
          "median_log10_p_value": -2.556039962175711,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 24,
          "total_answer_tokens": 73873,
          "discarded_tail_tokens": 1873,
          "median_p_value": 0.00011301230672415433,
          "median_log10_p_value": -3.9468742604867906,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 7,
          "total_answer_tokens": 73873,
          "discarded_tail_tokens": 3873,
          "median_p_value": 2.5102184958974715e-11,
          "median_log10_p_value": -10.600288474760927,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 3,
          "total_answer_tokens": 73873,
          "discarded_tail_tokens": 13873,
          "median_p_value": 1.588215933200479e-22,
          "median_log10_p_value": -21.799090451391233,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 2,
          "total_answer_tokens": 73873,
          "discarded_tail_tokens": 13873,
          "median_p_value": 2.6346947705400383e-28,
          "median_log10_p_value": -27.579269690564676,
          "status": "ok"
        }
      },
      "filtering": {
        "repetition_threshold": 0.5,
        "comparison": ">",
        "scope": "answer-internal adjacent token pairs; prompt excluded",
        "num_answers_before": 500,
        "num_answers_retained": 441,
        "num_answers_removed": 59,
        "fraction_answers_removed": 0.118,
        "total_answer_tokens_before": 115116,
        "total_answer_tokens_retained": 73873,
        "total_answer_tokens_removed": 41243,
        "removed_answer_ids": [
          "dolly-13384",
          "dolly-12156",
          "dolly-12241",
          "dolly-07923",
          "dolly-05908",
          "dolly-06622",
          "dolly-03614",
          "dolly-13004",
          "dolly-06765",
          "dolly-13505",
          "dolly-08884",
          "dolly-00303",
          "dolly-02186",
          "dolly-00844",
          "dolly-09058",
          "dolly-09930",
          "dolly-03157",
          "dolly-00143",
          "dolly-11078",
          "dolly-04856",
          "dolly-13779",
          "dolly-04624",
          "dolly-10697",
          "dolly-09311",
          "dolly-04686",
          "dolly-07117",
          "dolly-11987",
          "dolly-03726",
          "dolly-07605",
          "dolly-01118",
          "dolly-13445",
          "dolly-07936",
          "dolly-00170",
          "dolly-09988",
          "dolly-14265",
          "dolly-13610",
          "dolly-11445",
          "dolly-10519",
          "dolly-02451",
          "dolly-03231",
          "dolly-06932",
          "dolly-08607",
          "dolly-07944",
          "dolly-02069",
          "dolly-12065",
          "dolly-01723",
          "dolly-03319",
          "dolly-07407",
          "dolly-09062",
          "dolly-12001",
          "dolly-03624",
          "dolly-14069",
          "dolly-10153",
          "dolly-09816",
          "dolly-05810",
          "dolly-05355",
          "dolly-05634",
          "dolly-03113",
          "dolly-01356"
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
    "kgw": "/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.nonrepetitive_grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json"
  },
  "ppl": {
    "enabled": false
  },
  "evaluated_at": "2026-11-30T11:22:58+08:00",
  "kgw_file": "/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_test.jsonl",
  "clean_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
  "history_document": "/shared/wwx/EasyGAD/checkpoints/warmup_debias_delta3_fp32/04_cross_loss_sam/eval/wd_d3f_04_cross_loss_sam_dolly_report.md"
}
```

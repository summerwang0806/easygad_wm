
## 评估记录：2026-12-15T14:19:03+08:00

- 样本数：KGW 500，clean 500
- AUROC：0.353484
- 实际检测配置：`{"gamma": 0.5, "hash_key": 15485863, "seeding": "simple_1 (hash_key * previous_token_id)", "delta_by_label": {"kgw": 3.0, "clean": 3.0}}`
- ROUGE-L（同批 500 条原始 Dolly 回答作参考）：0.158903（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 原始 Dolly 参考文件：`/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl`
- ROUGE-L（同批 500 条 14B clean 教师回答作参考）：0.230172（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 14B clean 教师参考文件：`/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet`
- Best F1：0.666667（z 阈值 -39.153577135076034，TPR 1.000000，FPR 1.000000）
- TPR@FPR 及该工作点的 F1：

  | 目标 FPR | 实际 FPR | TPR | F1 | z 阈值 |
  |---:|---:|---:|---:|---:|
  | 1% | 0.010000 | 0.004000 | 0.007890 | 8.397339426643065 |
  | 5% | 0.048000 | 0.024000 | 0.044776 | 2.251436323159369 |
  | 10% | 0.100000 | 0.056000 | 0.096886 | 1.697749375254331 |

### Seq-Rep-3（全量回答，词级三元组重复率）

每条回答单独计算 1 - 不同三元组数 / 全部三元组数，再汇总逐回答算术平均和普通中位数；偶数条的中位数取中间两个值的算术平均。只对 answer 使用 split() 空白分词，保留大小写和标点；不包含 prompt，不跨回答拼接，不剔除严重重复回答，不按长度加权。少于 3 个词（含空回答）按 0 计入，数量单独列出；空回答数包含在短回答数内。数值以 0–1 比例报告。

| 文件组 | 样本数 | Seq-Rep-3 逐回答算术平均 ↓ | Seq-Rep-3 逐回答普通中位数 ↓ | 少于3词回答数 | 空回答数 |
|---|---:|---:|---:|---:|---:|
| kgw | 500 | 0.076760 | 0.021277 | 81 | 0 |
| clean | 500 | 0.159015 | 0.021919 | 1 | 0 |

- kgw: `/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.jsonl`；SHA256 `c43c9fdfad71504e0648bbee262956b3d0cb0eb56da4864a3dc939f07862faa2`。

- clean: `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13`。

两种逐条文本 p-value 统计（单侧正态近似；不是 AUROC 的显著性检验）：

去重规则：相同的 `(previous_token_id, token_id)` 只计一次；不修改回答文本。

| 数据 | 检测方式 | 有效样本 | p 均值 | p 中位数 | p≤0.01 | p≤0.05 | p≤0.10 |
|---|---|---:|---:|---:|---:|---:|---:|
| kgw | 原始 | 500/500 | 0.678789 | 0.824662 | 10 (2.00%) | 31 (6.20%) | 46 (9.20%) |
| kgw | token 对去重 | 500/500 | 0.573132 | 0.635597 | 2 (0.40%) | 12 (2.40%) | 23 (4.60%) |
| clean | 原始 | 500/500 | 0.538121 | 0.57157 | 22 (4.40%) | 54 (10.80%) | 73 (14.60%) |
| clean | token 对去重 | 500/500 | 0.537418 | 0.555154 | 5 (1.00%) | 25 (5.00%) | 46 (9.20%) |

KGW 的小 p 占比是该理论阈值下的检出率，clean 的小 p 占比是实测误报率。p≤0.05 不保证实际 FPR=5%；去重可改善重复带来的失真，但不保证完全校准。空回答不做显著性检验，p=null，并排除在有效样本统计之外。

逐条 p-value：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.p_values.jsonl`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl`

固定 token 分组 p-value（普通中位数；p 越大表示原单侧检验证据越弱）：

按教师 tokenizer 编码回答并无分隔拼接，精确分组；每组首 token 仅作上下文，其余 token 用本项目原 KGW 绿表评分；不去重，尾部不足一组丢弃；各组 p 排序后取普通中位数（偶数组取中间两个 p 的算术平均）。

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 292 | 1 | 159 | 0.865929 | 485/765 |
| 2000 | 1999 | 146 | 1 | 79 | 0.971358 | 485/1765 |
| 3000 | 2999 | 97 | 1 | 53 | 0.982134 | 1485/765 |
| 10000 | 9999 | 29 | 1 | 15 | 1 | 2485/9765 |
| 20000 | 19999 | 14 | 1 | 7 | 1 | 12485/19765 |
| 30000 | 29999 | 9 | 1 | 5 | 1 | 22485/9765 |

N/A 表示总 token 数不足一个完整组；组数为 1 或 2 时需结合逐组结果解释。极小 p 用科学计数法字符串保存，同时保留 log10(p)，避免浮点下溢为 0。

逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json`

剔除严重重复回答后的固定 token 分组 p-value（普通中位数）：

先独立筛选 KGW 和 clean：回答内部相邻 token 对重复比例严格大于 50% 时，剔除整条回答；prompt 不参与判断。保留回答按原顺序重新无分隔拼接，各组首 token 仅作上下文；组内不做 token 对去重，尾部不足一组丢弃。这是质量筛选补充指标，原始全样本统计另行保留。

| 数据 | 原回答数 | 剔除严重重复回答 | 保留回答数 | 原 tokens | 剔除 tokens | 保留 tokens |
|---|---:|---:|---:|---:|---:|---:|
| kgw | 500 | 165 (33.00%) | 335 | 292485 | 232820 | 59665 |
| clean | 500 | 88 (17.60%) | 412 | 159765 | 113883 | 45882 |

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 59 | 0.803515 | 45 | 0.636089 | 665/882 |
| 2000 | 1999 | 29 | 0.872998 | 22 | 0.796038 | 1665/1882 |
| 3000 | 2999 | 19 | 0.908736 | 15 | 0.738626 | 2665/882 |
| 10000 | 9999 | 5 | 0.999888 | 4 | 0.947597 | 9665/5882 |
| 20000 | 19999 | 2 | 0.999909 | 2 | 0.978374 | 19665/5882 |
| 30000 | 29999 | 1 | 0.999846 | 1 | 0.999568 | 29665/15882 |

N/A 表示筛选后不足一个完整组。各组 p 取普通中位数，偶数组取中间两个 p 的算术平均；组数较少时请结合逐组缓存解释。

剔除严重重复回答后的逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.nonrepetitive_grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json`

完整指标（JSON）：

```json
{
  "positive_class": "kgw",
  "score": "z_score (higher means more likely watermarked)",
  "num_kgw": 500,
  "num_clean": 500,
  "auroc": 0.35348400000000013,
  "best_f1": {
    "threshold": -39.153577135076034,
    "fpr": 1.0,
    "tpr": 1.0,
    "precision": 0.5,
    "f1": 0.6666666666666666,
    "tp": 500,
    "fp": 500,
    "tn": 0,
    "fn": 0
  },
  "tpr_at_fpr": {
    "1%": {
      "threshold": 8.397339426643065,
      "fpr": 0.01,
      "tpr": 0.004,
      "precision": 0.2857142857142857,
      "f1": 0.007889546351084811,
      "tp": 2,
      "fp": 5,
      "tn": 495,
      "fn": 498,
      "target_fpr": 0.01
    },
    "5%": {
      "threshold": 2.251436323159369,
      "fpr": 0.048,
      "tpr": 0.024,
      "precision": 0.3333333333333333,
      "f1": 0.04477611940298507,
      "tp": 12,
      "fp": 24,
      "tn": 476,
      "fn": 488,
      "target_fpr": 0.05
    },
    "10%": {
      "threshold": 1.697749375254331,
      "fpr": 0.1,
      "tpr": 0.056,
      "precision": 0.358974358974359,
      "f1": 0.09688581314878893,
      "tp": 28,
      "fp": 50,
      "tn": 450,
      "fn": 472,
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
    "mean": 0.1589029873978885,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl",
    "reference_source": "databricks/databricks-dolly-15k:response",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "rouge_l_teacher_clean": {
    "mean": 0.23017167054859036,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet",
    "reference_source": "Qwen2.5-14B clean teacher responses",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "seq_rep_3": {
    "kgw": {
      "mean": 0.0767598540929625,
      "median": 0.021276595744680882,
      "num_samples": 500,
      "num_short_answers": 81,
      "num_empty_answers": 0,
      "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.jsonl",
      "source_sha256": "c43c9fdfad71504e0648bbee262956b3d0cb0eb56da4864a3dc939f07862faa2",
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
        "mean": 0.6787885853571306,
        "median": 0.8246618704352937,
        "min": 1.8223366053095444e-60,
        "max": 1.0,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 10,
            "fraction": 0.02
          },
          "5%": {
            "alpha": 0.05,
            "count": 31,
            "fraction": 0.062
          },
          "10%": {
            "alpha": 0.1,
            "count": 46,
            "fraction": 0.092
          }
        }
      },
      "deduplicated": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.573131605882887,
        "median": 0.6355967494164085,
        "min": 0.004075485796751354,
        "max": 0.999966576478607,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 2,
            "fraction": 0.004
          },
          "5%": {
            "alpha": 0.05,
            "count": 12,
            "fraction": 0.024
          },
          "10%": {
            "alpha": 0.1,
            "count": 23,
            "fraction": 0.046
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.p_values.jsonl",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl"
  },
  "grouped_p_values": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 500,
      "total_answer_tokens": 292485,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 292,
          "total_answer_tokens": 292485,
          "discarded_tail_tokens": 485,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 146,
          "total_answer_tokens": 292485,
          "discarded_tail_tokens": 485,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 97,
          "total_answer_tokens": 292485,
          "discarded_tail_tokens": 1485,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 29,
          "total_answer_tokens": 292485,
          "discarded_tail_tokens": 2485,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 14,
          "total_answer_tokens": 292485,
          "discarded_tail_tokens": 12485,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 9,
          "total_answer_tokens": 292485,
          "discarded_tail_tokens": 22485,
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json"
  },
  "grouped_p_values_without_severe_repetition": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 335,
      "total_answer_tokens": 59665,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 59,
          "total_answer_tokens": 59665,
          "discarded_tail_tokens": 665,
          "median_p_value": 0.8035145961855219,
          "median_log10_p_value": -0.09500622968439155,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 29,
          "total_answer_tokens": 59665,
          "discarded_tail_tokens": 1665,
          "median_p_value": 0.87299841763893,
          "median_log10_p_value": -0.0589865434780544,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 19,
          "total_answer_tokens": 59665,
          "discarded_tail_tokens": 2665,
          "median_p_value": 0.9087363532468643,
          "median_log10_p_value": -0.0415620980081014,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 5,
          "total_answer_tokens": 59665,
          "discarded_tail_tokens": 9665,
          "median_p_value": 0.9998879542744065,
          "median_log10_p_value": -4.8663566669350866e-05,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 2,
          "total_answer_tokens": 59665,
          "discarded_tail_tokens": 19665,
          "median_p_value": 0.9999093111012858,
          "median_log10_p_value": -3.938747431181822e-05,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 1,
          "total_answer_tokens": 59665,
          "discarded_tail_tokens": 29665,
          "median_p_value": 0.9998460133419,
          "median_log10_p_value": -6.688070539985833e-05,
          "status": "ok"
        }
      },
      "filtering": {
        "repetition_threshold": 0.5,
        "comparison": ">",
        "scope": "answer-internal adjacent token pairs; prompt excluded",
        "num_answers_before": 500,
        "num_answers_retained": 335,
        "num_answers_removed": 165,
        "fraction_answers_removed": 0.33,
        "total_answer_tokens_before": 292485,
        "total_answer_tokens_retained": 59665,
        "total_answer_tokens_removed": 232820,
        "removed_answer_ids": [
          "dolly-10119",
          "dolly-00423",
          "dolly-14108",
          "dolly-13257",
          "dolly-03060",
          "dolly-12241",
          "dolly-00944",
          "dolly-07923",
          "dolly-05775",
          "dolly-05908",
          "dolly-04979",
          "dolly-05185",
          "dolly-11405",
          "dolly-07788",
          "dolly-02660",
          "dolly-14389",
          "dolly-14854",
          "dolly-02296",
          "dolly-07239",
          "dolly-13565",
          "dolly-06765",
          "dolly-14666",
          "dolly-08709",
          "dolly-01947",
          "dolly-08884",
          "dolly-12659",
          "dolly-00303",
          "dolly-09590",
          "dolly-00420",
          "dolly-02678",
          "dolly-10208",
          "dolly-02761",
          "dolly-02186",
          "dolly-14060",
          "dolly-01174",
          "dolly-11623",
          "dolly-00996",
          "dolly-05906",
          "dolly-07337",
          "dolly-01470",
          "dolly-04421",
          "dolly-02122",
          "dolly-13749",
          "dolly-07983",
          "dolly-09109",
          "dolly-08457",
          "dolly-02223",
          "dolly-04949",
          "dolly-01517",
          "dolly-08887",
          "dolly-01567",
          "dolly-09726",
          "dolly-05637",
          "dolly-08454",
          "dolly-11348",
          "dolly-05364",
          "dolly-07317",
          "dolly-04141",
          "dolly-02320",
          "dolly-07314",
          "dolly-03209",
          "dolly-06227",
          "dolly-05033",
          "dolly-00143",
          "dolly-02844",
          "dolly-00342",
          "dolly-02434",
          "dolly-11078",
          "dolly-04025",
          "dolly-04687",
          "dolly-09457",
          "dolly-09465",
          "dolly-13779",
          "dolly-10697",
          "dolly-01162",
          "dolly-06025",
          "dolly-14464",
          "dolly-09311",
          "dolly-08936",
          "dolly-06648",
          "dolly-05610",
          "dolly-05605",
          "dolly-14358",
          "dolly-13001",
          "dolly-01028",
          "dolly-14916",
          "dolly-05489",
          "dolly-04686",
          "dolly-04273",
          "dolly-14700",
          "dolly-12371",
          "dolly-07132",
          "dolly-07355",
          "dolly-14739",
          "dolly-11987",
          "dolly-03726",
          "dolly-05761",
          "dolly-05628",
          "dolly-11466",
          "dolly-04773",
          "dolly-00900",
          "dolly-09334",
          "dolly-01118",
          "dolly-11413",
          "dolly-07936",
          "dolly-09108",
          "dolly-02032",
          "dolly-14265",
          "dolly-07122",
          "dolly-11445",
          "dolly-07427",
          "dolly-08202",
          "dolly-09563",
          "dolly-06895",
          "dolly-12916",
          "dolly-02451",
          "dolly-06006",
          "dolly-06238",
          "dolly-04190",
          "dolly-06824",
          "dolly-14842",
          "dolly-08607",
          "dolly-09288",
          "dolly-08355",
          "dolly-11386",
          "dolly-02069",
          "dolly-12065",
          "dolly-00148",
          "dolly-08451",
          "dolly-08211",
          "dolly-01260",
          "dolly-07635",
          "dolly-10037",
          "dolly-08268",
          "dolly-03319",
          "dolly-05067",
          "dolly-11665",
          "dolly-14465",
          "dolly-09375",
          "dolly-01309",
          "dolly-09062",
          "dolly-04853",
          "dolly-09420",
          "dolly-02816",
          "dolly-10389",
          "dolly-07780",
          "dolly-08222",
          "dolly-09442",
          "dolly-14947",
          "dolly-06628",
          "dolly-12273",
          "dolly-10476",
          "dolly-11047",
          "dolly-00407",
          "dolly-05355",
          "dolly-06970",
          "dolly-05634",
          "dolly-11106",
          "dolly-01718",
          "dolly-11440",
          "dolly-14702",
          "dolly-05393",
          "dolly-13235",
          "dolly-13039",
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.nonrepetitive_grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json"
  },
  "ppl": {
    "enabled": false
  },
  "evaluated_at": "2026-12-15T14:19:03+08:00",
  "kgw_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_test.jsonl",
  "clean_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
  "history_document": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_sw0_b8_s42/dolly_quality/wd_11_matched_ps_full_sw0_b8_s42_dolly_report.md"
}
```

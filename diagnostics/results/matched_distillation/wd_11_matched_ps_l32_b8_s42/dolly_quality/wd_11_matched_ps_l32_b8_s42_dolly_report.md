
## 评估记录：2026-12-15T13:23:15+08:00

- 样本数：KGW 500，clean 500
- AUROC：0.571678
- 实际检测配置：`{"gamma": 0.5, "hash_key": 15485863, "seeding": "simple_1 (hash_key * previous_token_id)", "delta_by_label": {"kgw": 3.0, "clean": 3.0}}`
- ROUGE-L（同批 500 条原始 Dolly 回答作参考）：0.197908（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 原始 Dolly 参考文件：`/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl`
- ROUGE-L（同批 500 条 14B clean 教师回答作参考）：0.258039（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 14B clean 教师参考文件：`/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet`
- Best F1：0.673525（z 阈值 -4.111111111111111，TPR 0.982000，FPR 0.934000）
- TPR@FPR 及该工作点的 F1：

  | 目标 FPR | 实际 FPR | TPR | F1 | z 阈值 |
  |---:|---:|---:|---:|---:|
  | 1% | 0.002000 | 0.188000 | 0.315966 | 36.23203577866784 |
  | 5% | 0.046000 | 0.214000 | 0.339683 | 2.2936585546278225 |
  | 10% | 0.100000 | 0.250000 | 0.370370 | 1.7131723058681212 |

### Seq-Rep-3（全量回答，词级三元组重复率）

每条回答单独计算 1 - 不同三元组数 / 全部三元组数，再汇总逐回答算术平均和普通中位数；偶数条的中位数取中间两个值的算术平均。只对 answer 使用 split() 空白分词，保留大小写和标点；不包含 prompt，不跨回答拼接，不剔除严重重复回答，不按长度加权。少于 3 个词（含空回答）按 0 计入，数量单独列出；空回答数包含在短回答数内。数值以 0–1 比例报告。

| 文件组 | 样本数 | Seq-Rep-3 逐回答算术平均 ↓ | Seq-Rep-3 逐回答普通中位数 ↓ | 少于3词回答数 | 空回答数 |
|---|---:|---:|---:|---:|---:|
| kgw | 500 | 0.077147 | 0.009575 | 44 | 0 |
| clean | 500 | 0.159015 | 0.021919 | 1 | 0 |

- kgw: `/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.jsonl`；SHA256 `eedc2f7ee3ea062e69ff164a640746b4eedb3cbe19ab8f0ffa7c01f8bac93ed5`。

- clean: `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13`。

两种逐条文本 p-value 统计（单侧正态近似；不是 AUROC 的显著性检验）：

去重规则：相同的 `(previous_token_id, token_id)` 只计一次；不修改回答文本。

| 数据 | 检测方式 | 有效样本 | p 均值 | p 中位数 | p≤0.01 | p≤0.05 | p≤0.10 |
|---|---|---:|---:|---:|---:|---:|---:|
| kgw | 原始 | 500/500 | 0.467419 | 0.5 | 106 (21.20%) | 126 (25.20%) | 147 (29.40%) |
| kgw | token 对去重 | 500/500 | 0.530953 | 0.557631 | 3 (0.60%) | 30 (6.00%) | 62 (12.40%) |
| clean | 原始 | 500/500 | 0.538121 | 0.57157 | 22 (4.40%) | 54 (10.80%) | 73 (14.60%) |
| clean | token 对去重 | 500/500 | 0.537418 | 0.555154 | 5 (1.00%) | 25 (5.00%) | 46 (9.20%) |

KGW 的小 p 占比是该理论阈值下的检出率，clean 的小 p 占比是实测误报率。p≤0.05 不保证实际 FPR=5%；去重可改善重复带来的失真，但不保证完全校准。空回答不做显著性检验，p=null，并排除在有效样本统计之外。

逐条 p-value：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.p_values.jsonl`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl`

固定 token 分组 p-value（普通中位数；p 越大表示原单侧检验证据越弱）：

按教师 tokenizer 编码回答并无分隔拼接，精确分组；每组首 token 仅作上下文，其余 token 用本项目原 KGW 绿表评分；不去重，尾部不足一组丢弃；各组 p 排序后取普通中位数（偶数组取中间两个 p 的算术平均）。

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 227 | 8.61374e-124 | 159 | 0.865929 | 743/765 |
| 2000 | 1999 | 113 | 4.73481e-202 | 79 | 0.971358 | 1743/1765 |
| 3000 | 2999 | 75 | 1.10331993253e-318 | 53 | 0.982134 | 2743/765 |
| 10000 | 9999 | 22 | 5.89416257931e-902 | 15 | 1 | 7743/9765 |
| 20000 | 19999 | 11 | 4.1994384022e-1584 | 7 | 1 | 7743/19765 |
| 30000 | 29999 | 7 | 6.78562260721e-2626 | 5 | 1 | 17743/9765 |

N/A 表示总 token 数不足一个完整组；组数为 1 或 2 时需结合逐组结果解释。极小 p 用科学计数法字符串保存，同时保留 log10(p)，避免浮点下溢为 0。

逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json`

剔除严重重复回答后的固定 token 分组 p-value（普通中位数）：

先独立筛选 KGW 和 clean：回答内部相邻 token 对重复比例严格大于 50% 时，剔除整条回答；prompt 不参与判断。保留回答按原顺序重新无分隔拼接，各组首 token 仅作上下文；组内不做 token 对去重，尾部不足一组丢弃。这是质量筛选补充指标，原始全样本统计另行保留。

| 数据 | 原回答数 | 剔除严重重复回答 | 保留回答数 | 原 tokens | 剔除 tokens | 保留 tokens |
|---|---:|---:|---:|---:|---:|---:|
| kgw | 500 | 124 (24.80%) | 376 | 227743 | 169863 | 57880 |
| clean | 500 | 88 (17.60%) | 412 | 159765 | 113883 | 45882 |

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 57 | 0.836653 | 45 | 0.636089 | 880/882 |
| 2000 | 1999 | 28 | 0.831671 | 22 | 0.796038 | 1880/1882 |
| 3000 | 2999 | 19 | 0.88942 | 15 | 0.738626 | 880/882 |
| 10000 | 9999 | 5 | 0.981696 | 4 | 0.947597 | 7880/5882 |
| 20000 | 19999 | 2 | 0.999877 | 2 | 0.978374 | 17880/5882 |
| 30000 | 29999 | 1 | 1 | 1 | 0.999568 | 27880/15882 |

N/A 表示筛选后不足一个完整组。各组 p 取普通中位数，偶数组取中间两个 p 的算术平均；组数较少时请结合逐组缓存解释。

剔除严重重复回答后的逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.nonrepetitive_grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json`

完整指标（JSON）：

```json
{
  "positive_class": "kgw",
  "score": "z_score (higher means more likely watermarked)",
  "num_kgw": 500,
  "num_clean": 500,
  "auroc": 0.5716779999999995,
  "best_f1": {
    "threshold": -4.111111111111111,
    "fpr": 0.934,
    "tpr": 0.982,
    "precision": 0.5125260960334029,
    "f1": 0.6735253772290809,
    "tp": 491,
    "fp": 467,
    "tn": 33,
    "fn": 9
  },
  "tpr_at_fpr": {
    "1%": {
      "threshold": 36.23203577866784,
      "fpr": 0.002,
      "tpr": 0.188,
      "precision": 0.9894736842105263,
      "f1": 0.3159663865546219,
      "tp": 94,
      "fp": 1,
      "tn": 499,
      "fn": 406,
      "target_fpr": 0.01
    },
    "5%": {
      "threshold": 2.2936585546278225,
      "fpr": 0.046,
      "tpr": 0.214,
      "precision": 0.823076923076923,
      "f1": 0.3396825396825397,
      "tp": 107,
      "fp": 23,
      "tn": 477,
      "fn": 393,
      "target_fpr": 0.05
    },
    "10%": {
      "threshold": 1.7131723058681212,
      "fpr": 0.1,
      "tpr": 0.25,
      "precision": 0.7142857142857143,
      "f1": 0.37037037037037035,
      "tp": 125,
      "fp": 50,
      "tn": 450,
      "fn": 375,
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
    "mean": 0.19790791993897097,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl",
    "reference_source": "databricks/databricks-dolly-15k:response",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "rouge_l_teacher_clean": {
    "mean": 0.25803914879515477,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet",
    "reference_source": "Qwen2.5-14B clean teacher responses",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "seq_rep_3": {
    "kgw": {
      "mean": 0.07714718153825216,
      "median": 0.00957485798057539,
      "num_samples": 500,
      "num_short_answers": 44,
      "num_empty_answers": 0,
      "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.jsonl",
      "source_sha256": "eedc2f7ee3ea062e69ff164a640746b4eedb3cbe19ab8f0ffa7c01f8bac93ed5",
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
        "mean": 0.46741931871713294,
        "median": 0.5,
        "min": 0.0,
        "max": 1.0,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 106,
            "fraction": 0.212
          },
          "5%": {
            "alpha": 0.05,
            "count": 126,
            "fraction": 0.252
          },
          "10%": {
            "alpha": 0.1,
            "count": 147,
            "fraction": 0.294
          }
        }
      },
      "deduplicated": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.530952959996243,
        "median": 0.5576309069304658,
        "min": 0.002254349182452122,
        "max": 0.9997707582599442,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 3,
            "fraction": 0.006
          },
          "5%": {
            "alpha": 0.05,
            "count": 30,
            "fraction": 0.06
          },
          "10%": {
            "alpha": 0.1,
            "count": 62,
            "fraction": 0.124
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.p_values.jsonl",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl"
  },
  "grouped_p_values": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 500,
      "total_answer_tokens": 227743,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 227,
          "total_answer_tokens": 227743,
          "discarded_tail_tokens": 743,
          "median_p_value": 8.613744005439385e-124,
          "median_log10_p_value": -123.0648080393156,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 113,
          "total_answer_tokens": 227743,
          "discarded_tail_tokens": 1743,
          "median_p_value": 4.734806851553926e-202,
          "median_log10_p_value": -201.32469773260897,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 75,
          "total_answer_tokens": 227743,
          "discarded_tail_tokens": 2743,
          "median_p_value": "1.10331993253e-318",
          "median_log10_p_value": -317.9572985358033,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 22,
          "total_answer_tokens": 227743,
          "discarded_tail_tokens": 7743,
          "median_p_value": "5.89416257931e-902",
          "median_log10_p_value": -901.22957788913,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 11,
          "total_answer_tokens": 227743,
          "discarded_tail_tokens": 7743,
          "median_p_value": "4.1994384022e-1584",
          "median_log10_p_value": -1583.3768087846342,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 7,
          "total_answer_tokens": 227743,
          "discarded_tail_tokens": 17743,
          "median_p_value": "6.78562260721e-2626",
          "median_log10_p_value": -2625.1684102979716,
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json"
  },
  "grouped_p_values_without_severe_repetition": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 376,
      "total_answer_tokens": 57880,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 57,
          "total_answer_tokens": 57880,
          "discarded_tail_tokens": 880,
          "median_p_value": 0.8366534712862973,
          "median_log10_p_value": -0.07745438271201695,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 28,
          "total_answer_tokens": 57880,
          "discarded_tail_tokens": 1880,
          "median_p_value": 0.8316706747186878,
          "median_log10_p_value": -0.08004861176945424,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 19,
          "total_answer_tokens": 57880,
          "discarded_tail_tokens": 880,
          "median_p_value": 0.8894202940942544,
          "median_log10_p_value": -0.050892965383375954,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 5,
          "total_answer_tokens": 57880,
          "discarded_tail_tokens": 7880,
          "median_p_value": 0.9816957935814982,
          "median_log10_p_value": -0.00802306988782215,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 2,
          "total_answer_tokens": 57880,
          "discarded_tail_tokens": 17880,
          "median_p_value": 0.9998774736627507,
          "median_log10_p_value": -5.3215772388567437e-05,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 1,
          "total_answer_tokens": 57880,
          "discarded_tail_tokens": 27880,
          "median_p_value": 0.9999999999994559,
          "median_log10_p_value": -2.363084456789473e-13,
          "status": "ok"
        }
      },
      "filtering": {
        "repetition_threshold": 0.5,
        "comparison": ">",
        "scope": "answer-internal adjacent token pairs; prompt excluded",
        "num_answers_before": 500,
        "num_answers_retained": 376,
        "num_answers_removed": 124,
        "fraction_answers_removed": 0.248,
        "total_answer_tokens_before": 227743,
        "total_answer_tokens_retained": 57880,
        "total_answer_tokens_removed": 169863,
        "removed_answer_ids": [
          "dolly-10119",
          "dolly-00423",
          "dolly-12156",
          "dolly-14108",
          "dolly-13257",
          "dolly-03060",
          "dolly-08133",
          "dolly-12241",
          "dolly-07923",
          "dolly-05908",
          "dolly-07788",
          "dolly-14389",
          "dolly-02097",
          "dolly-03614",
          "dolly-13565",
          "dolly-14666",
          "dolly-01947",
          "dolly-08884",
          "dolly-12659",
          "dolly-00303",
          "dolly-00997",
          "dolly-00420",
          "dolly-02678",
          "dolly-10208",
          "dolly-02004",
          "dolly-02186",
          "dolly-10398",
          "dolly-14060",
          "dolly-01174",
          "dolly-00996",
          "dolly-05906",
          "dolly-00844",
          "dolly-14859",
          "dolly-01470",
          "dolly-09109",
          "dolly-07027",
          "dolly-08457",
          "dolly-04949",
          "dolly-05637",
          "dolly-08454",
          "dolly-12588",
          "dolly-08406",
          "dolly-04141",
          "dolly-07314",
          "dolly-03209",
          "dolly-07399",
          "dolly-00143",
          "dolly-11078",
          "dolly-14483",
          "dolly-09457",
          "dolly-13779",
          "dolly-09935",
          "dolly-10697",
          "dolly-13422",
          "dolly-06920",
          "dolly-14464",
          "dolly-09311",
          "dolly-05605",
          "dolly-14358",
          "dolly-08121",
          "dolly-01342",
          "dolly-04438",
          "dolly-04589",
          "dolly-14838",
          "dolly-04686",
          "dolly-14700",
          "dolly-08230",
          "dolly-01239",
          "dolly-07355",
          "dolly-12951",
          "dolly-03726",
          "dolly-11466",
          "dolly-04773",
          "dolly-01206",
          "dolly-09334",
          "dolly-08911",
          "dolly-02628",
          "dolly-11413",
          "dolly-13445",
          "dolly-07936",
          "dolly-02032",
          "dolly-09988",
          "dolly-07122",
          "dolly-13610",
          "dolly-11445",
          "dolly-08202",
          "dolly-09563",
          "dolly-12916",
          "dolly-02451",
          "dolly-06006",
          "dolly-04190",
          "dolly-06824",
          "dolly-14842",
          "dolly-01653",
          "dolly-05352",
          "dolly-08607",
          "dolly-07944",
          "dolly-08355",
          "dolly-11386",
          "dolly-12065",
          "dolly-00148",
          "dolly-07635",
          "dolly-03319",
          "dolly-01309",
          "dolly-07407",
          "dolly-09062",
          "dolly-04853",
          "dolly-09420",
          "dolly-07780",
          "dolly-03916",
          "dolly-12812",
          "dolly-12001",
          "dolly-11241",
          "dolly-14069",
          "dolly-10153",
          "dolly-06628",
          "dolly-12034",
          "dolly-11182",
          "dolly-05355",
          "dolly-06970",
          "dolly-05634",
          "dolly-11106",
          "dolly-01356",
          "dolly-05393"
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.nonrepetitive_grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json"
  },
  "ppl": {
    "enabled": false
  },
  "evaluated_at": "2026-12-15T13:23:15+08:00",
  "kgw_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_test.jsonl",
  "clean_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
  "history_document": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_l32_b8_s42/dolly_quality/wd_11_matched_ps_l32_b8_s42_dolly_report.md"
}
```

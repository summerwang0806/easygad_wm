
## 评估记录：2026-12-15T13:15:23+08:00

- 样本数：KGW 500，clean 500
- AUROC：0.297410
- 实际检测配置：`{"gamma": 0.5, "hash_key": 15485863, "seeding": "simple_1 (hash_key * previous_token_id)", "delta_by_label": {"kgw": 3.0, "clean": 3.0}}`
- ROUGE-L（同批 500 条原始 Dolly 回答作参考）：0.185295（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 原始 Dolly 参考文件：`/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl`
- ROUGE-L（同批 500 条 14B clean 教师回答作参考）：0.234852（KGW 文件中的采样回答，逐条 F1 平均，use_stemmer=True）
- 14B clean 教师参考文件：`/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet`
- Best F1：0.666667（z 阈值 -39.153577135076034，TPR 1.000000，FPR 1.000000）
- TPR@FPR 及该工作点的 F1：

  | 目标 FPR | 实际 FPR | TPR | F1 | z 阈值 |
  |---:|---:|---:|---:|---:|
  | 1% | 0.010000 | 0.004000 | 0.007890 | 11.584045241912115 |
  | 5% | 0.050000 | 0.018000 | 0.033708 | 2.23606797749979 |
  | 10% | 0.092000 | 0.030000 | 0.053476 | 1.7801724872907798 |

### Seq-Rep-3（全量回答，词级三元组重复率）

每条回答单独计算 1 - 不同三元组数 / 全部三元组数，再汇总逐回答算术平均和普通中位数；偶数条的中位数取中间两个值的算术平均。只对 answer 使用 split() 空白分词，保留大小写和标点；不包含 prompt，不跨回答拼接，不剔除严重重复回答，不按长度加权。少于 3 个词（含空回答）按 0 计入，数量单独列出；空回答数包含在短回答数内。数值以 0–1 比例报告。

| 文件组 | 样本数 | Seq-Rep-3 逐回答算术平均 ↓ | Seq-Rep-3 逐回答普通中位数 ↓ | 少于3词回答数 | 空回答数 |
|---|---:|---:|---:|---:|---:|
| kgw | 500 | 0.050620 | 0.000000 | 74 | 0 |
| clean | 500 | 0.159015 | 0.021919 | 1 | 0 |

- kgw: `/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.jsonl`；SHA256 `478cf5ae9a3fa955bb218c32a6ad91aa6a66e0bb8d1624bcb5674a02ed97f814`。

- clean: `/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13`。

两种逐条文本 p-value 统计（单侧正态近似；不是 AUROC 的显著性检验）：

去重规则：相同的 `(previous_token_id, token_id)` 只计一次；不修改回答文本。

| 数据 | 检测方式 | 有效样本 | p 均值 | p 中位数 | p≤0.01 | p≤0.05 | p≤0.10 |
|---|---|---:|---:|---:|---:|---:|---:|
| kgw | 原始 | 500/500 | 0.735529 | 0.908468 | 7 (1.40%) | 16 (3.20%) | 34 (6.80%) |
| kgw | token 对去重 | 500/500 | 0.589838 | 0.619684 | 2 (0.40%) | 10 (2.00%) | 24 (4.80%) |
| clean | 原始 | 500/500 | 0.538121 | 0.57157 | 22 (4.40%) | 54 (10.80%) | 73 (14.60%) |
| clean | token 对去重 | 500/500 | 0.537418 | 0.555154 | 5 (1.00%) | 25 (5.00%) | 46 (9.20%) |

KGW 的小 p 占比是该理论阈值下的检出率，clean 的小 p 占比是实测误报率。p≤0.05 不保证实际 FPR=5%；去重可改善重复带来的失真，但不保证完全校准。空回答不做显著性检验，p=null，并排除在有效样本统计之外。

逐条 p-value：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.p_values.jsonl`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl`

固定 token 分组 p-value（普通中位数；p 越大表示原单侧检验证据越弱）：

按教师 tokenizer 编码回答并无分隔拼接，精确分组；每组首 token 仅作上下文，其余 token 用本项目原 KGW 绿表评分；不去重，尾部不足一组丢弃；各组 p 排序后取普通中位数（偶数组取中间两个 p 的算术平均）。

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 336 | 1 | 159 | 0.865929 | 520/765 |
| 2000 | 1999 | 168 | 1 | 79 | 0.971358 | 520/1765 |
| 3000 | 2999 | 112 | 1 | 53 | 0.982134 | 520/765 |
| 10000 | 9999 | 33 | 1 | 15 | 1 | 6520/9765 |
| 20000 | 19999 | 16 | 1 | 7 | 1 | 16520/19765 |
| 30000 | 29999 | 11 | 1 | 5 | 1 | 6520/9765 |

N/A 表示总 token 数不足一个完整组；组数为 1 或 2 时需结合逐组结果解释。极小 p 用科学计数法字符串保存，同时保留 log10(p)，避免浮点下溢为 0。

逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json`

剔除严重重复回答后的固定 token 分组 p-value（普通中位数）：

先独立筛选 KGW 和 clean：回答内部相邻 token 对重复比例严格大于 50% 时，剔除整条回答；prompt 不参与判断。保留回答按原顺序重新无分隔拼接，各组首 token 仅作上下文；组内不做 token 对去重，尾部不足一组丢弃。这是质量筛选补充指标，原始全样本统计另行保留。

| 数据 | 原回答数 | 剔除严重重复回答 | 保留回答数 | 原 tokens | 剔除 tokens | 保留 tokens |
|---|---:|---:|---:|---:|---:|---:|
| kgw | 500 | 199 (39.80%) | 301 | 336520 | 294416 | 42104 |
| clean | 500 | 88 (17.60%) | 412 | 159765 | 113883 | 45882 |

| 每组 token 数 | 计分 token 数 | KGW 组数 | KGW median p ↑ | clean 组数 | clean median p | KGW/clean 丢弃尾部 tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 999 | 42 | 0.86545 | 45 | 0.636089 | 104/882 |
| 2000 | 1999 | 21 | 0.948738 | 22 | 0.796038 | 104/1882 |
| 3000 | 2999 | 14 | 0.938084 | 15 | 0.738626 | 104/882 |
| 10000 | 9999 | 4 | 0.99786 | 4 | 0.947597 | 2104/5882 |
| 20000 | 19999 | 2 | 0.999983 | 2 | 0.978374 | 2104/5882 |
| 30000 | 29999 | 1 | 1 | 1 | 0.999568 | 12104/15882 |

N/A 表示筛选后不足一个完整组。各组 p 取普通中位数，偶数组取中间两个 p 的算术平均；组数较少时请结合逐组缓存解释。

剔除严重重复回答后的逐组 p-value 缓存：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.nonrepetitive_grouped_p_values.json`；`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json`

完整指标（JSON）：

```json
{
  "positive_class": "kgw",
  "score": "z_score (higher means more likely watermarked)",
  "num_kgw": 500,
  "num_clean": 500,
  "auroc": 0.2974099999999998,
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
      "threshold": 11.584045241912115,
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
      "threshold": 2.23606797749979,
      "fpr": 0.05,
      "tpr": 0.018,
      "precision": 0.2647058823529412,
      "f1": 0.03370786516853932,
      "tp": 9,
      "fp": 25,
      "tn": 475,
      "fn": 491,
      "target_fpr": 0.05
    },
    "10%": {
      "threshold": 1.7801724872907798,
      "fpr": 0.092,
      "tpr": 0.03,
      "precision": 0.2459016393442623,
      "f1": 0.053475935828877004,
      "tp": 15,
      "fp": 46,
      "tn": 454,
      "fn": 485,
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
    "mean": 0.18529535738231592,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/text_quality/references/dolly_human_500.jsonl",
    "reference_source": "databricks/databricks-dolly-15k:response",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "rouge_l_teacher_clean": {
    "mean": 0.2348519892879908,
    "num_samples": 500,
    "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.jsonl",
    "reference_file": "/shared/wwx/EasyGAD/data/dolly15k_qwen2_5_14b_clean_test.parquet",
    "reference_source": "Qwen2.5-14B clean teacher responses",
    "metric": "rougeL",
    "measure": "fmeasure",
    "use_stemmer": true,
    "aggregation": "unweighted mean of per-sample ROUGE-L F1"
  },
  "seq_rep_3": {
    "kgw": {
      "mean": 0.05061989917747666,
      "median": 0.0,
      "num_samples": 500,
      "num_short_answers": 74,
      "num_empty_answers": 0,
      "evaluated_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.jsonl",
      "source_sha256": "478cf5ae9a3fa955bb218c32a6ad91aa6a66e0bb8d1624bcb5674a02ed97f814",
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
        "mean": 0.7355285357060294,
        "median": 0.908467864230432,
        "min": 0.0,
        "max": 1.0,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 7,
            "fraction": 0.014
          },
          "5%": {
            "alpha": 0.05,
            "count": 16,
            "fraction": 0.032
          },
          "10%": {
            "alpha": 0.1,
            "count": 34,
            "fraction": 0.068
          }
        }
      },
      "deduplicated": {
        "n_total": 500,
        "n_valid": 500,
        "n_invalid": 0,
        "mean": 0.5898379911546504,
        "median": 0.6196839839580233,
        "min": 0.008413704741378432,
        "max": 0.9985812275556039,
        "at_alpha": {
          "1%": {
            "alpha": 0.01,
            "count": 2,
            "fraction": 0.004
          },
          "5%": {
            "alpha": 0.05,
            "count": 10,
            "fraction": 0.02
          },
          "10%": {
            "alpha": 0.1,
            "count": 24,
            "fraction": 0.048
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.p_values.jsonl",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.p_values.jsonl"
  },
  "grouped_p_values": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 500,
      "total_answer_tokens": 336520,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 336,
          "total_answer_tokens": 336520,
          "discarded_tail_tokens": 520,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 168,
          "total_answer_tokens": 336520,
          "discarded_tail_tokens": 520,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 112,
          "total_answer_tokens": 336520,
          "discarded_tail_tokens": 520,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 33,
          "total_answer_tokens": 336520,
          "discarded_tail_tokens": 6520,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 16,
          "total_answer_tokens": 336520,
          "discarded_tail_tokens": 16520,
          "median_p_value": 1.0,
          "median_log10_p_value": 0.0,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 11,
          "total_answer_tokens": 336520,
          "discarded_tail_tokens": 6520,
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.grouped_p_values.json"
  },
  "grouped_p_values_without_severe_repetition": {
    "kgw": {
      "aggregation": "ordinary_median",
      "num_answers": 301,
      "total_answer_tokens": 42104,
      "budgets": {
        "1000": {
          "group_token_count": 1000,
          "scored_tokens_per_group": 999,
          "num_groups": 42,
          "total_answer_tokens": 42104,
          "discarded_tail_tokens": 104,
          "median_p_value": 0.8654501230414451,
          "median_log10_p_value": -0.06275795599430183,
          "status": "ok"
        },
        "2000": {
          "group_token_count": 2000,
          "scored_tokens_per_group": 1999,
          "num_groups": 21,
          "total_answer_tokens": 42104,
          "discarded_tail_tokens": 104,
          "median_p_value": 0.9487379293217193,
          "median_log10_p_value": -0.022853736537641747,
          "status": "ok"
        },
        "3000": {
          "group_token_count": 3000,
          "scored_tokens_per_group": 2999,
          "num_groups": 14,
          "total_answer_tokens": 42104,
          "discarded_tail_tokens": 104,
          "median_p_value": 0.9380835622442467,
          "median_log10_p_value": -0.027758473982147806,
          "status": "ok"
        },
        "10000": {
          "group_token_count": 10000,
          "scored_tokens_per_group": 9999,
          "num_groups": 4,
          "total_answer_tokens": 42104,
          "discarded_tail_tokens": 2104,
          "median_p_value": 0.9978598255892949,
          "median_log10_p_value": -0.0009304619678603916,
          "status": "ok"
        },
        "20000": {
          "group_token_count": 20000,
          "scored_tokens_per_group": 19999,
          "num_groups": 2,
          "total_answer_tokens": 42104,
          "discarded_tail_tokens": 2104,
          "median_p_value": 0.9999828513856234,
          "median_log10_p_value": -7.447612454351942e-06,
          "status": "ok"
        },
        "30000": {
          "group_token_count": 30000,
          "scored_tokens_per_group": 29999,
          "num_groups": 1,
          "total_answer_tokens": 42104,
          "discarded_tail_tokens": 12104,
          "median_p_value": 0.99999999825159,
          "median_log10_p_value": -7.593248037632756e-10,
          "status": "ok"
        }
      },
      "filtering": {
        "repetition_threshold": 0.5,
        "comparison": ">",
        "scope": "answer-internal adjacent token pairs; prompt excluded",
        "num_answers_before": 500,
        "num_answers_retained": 301,
        "num_answers_removed": 199,
        "fraction_answers_removed": 0.398,
        "total_answer_tokens_before": 336520,
        "total_answer_tokens_retained": 42104,
        "total_answer_tokens_removed": 294416,
        "removed_answer_ids": [
          "dolly-10119",
          "dolly-00423",
          "dolly-12156",
          "dolly-00135",
          "dolly-14108",
          "dolly-13257",
          "dolly-03060",
          "dolly-08133",
          "dolly-12241",
          "dolly-05775",
          "dolly-05908",
          "dolly-04979",
          "dolly-12108",
          "dolly-03466",
          "dolly-01134",
          "dolly-00122",
          "dolly-11310",
          "dolly-14389",
          "dolly-13746",
          "dolly-02097",
          "dolly-14854",
          "dolly-02296",
          "dolly-07239",
          "dolly-02732",
          "dolly-13565",
          "dolly-13004",
          "dolly-06765",
          "dolly-14666",
          "dolly-08709",
          "dolly-13505",
          "dolly-08884",
          "dolly-12659",
          "dolly-08283",
          "dolly-00303",
          "dolly-09590",
          "dolly-11014",
          "dolly-02678",
          "dolly-10208",
          "dolly-02186",
          "dolly-10398",
          "dolly-00888",
          "dolly-04865",
          "dolly-01174",
          "dolly-04362",
          "dolly-11623",
          "dolly-00996",
          "dolly-05906",
          "dolly-07337",
          "dolly-00844",
          "dolly-09819",
          "dolly-01470",
          "dolly-04421",
          "dolly-02122",
          "dolly-13749",
          "dolly-07983",
          "dolly-05394",
          "dolly-09109",
          "dolly-08457",
          "dolly-01092",
          "dolly-02223",
          "dolly-04949",
          "dolly-01517",
          "dolly-00956",
          "dolly-08887",
          "dolly-05637",
          "dolly-08574",
          "dolly-08406",
          "dolly-05364",
          "dolly-04141",
          "dolly-02320",
          "dolly-07314",
          "dolly-03209",
          "dolly-02887",
          "dolly-06227",
          "dolly-03157",
          "dolly-00143",
          "dolly-12894",
          "dolly-02844",
          "dolly-00342",
          "dolly-02434",
          "dolly-11078",
          "dolly-04687",
          "dolly-09457",
          "dolly-13779",
          "dolly-09935",
          "dolly-04624",
          "dolly-10697",
          "dolly-13327",
          "dolly-05752",
          "dolly-06025",
          "dolly-14464",
          "dolly-09311",
          "dolly-02811",
          "dolly-13981",
          "dolly-08625",
          "dolly-06648",
          "dolly-08541",
          "dolly-05610",
          "dolly-05605",
          "dolly-14358",
          "dolly-14084",
          "dolly-08121",
          "dolly-03250",
          "dolly-01342",
          "dolly-04589",
          "dolly-01028",
          "dolly-14916",
          "dolly-14032",
          "dolly-05489",
          "dolly-06269",
          "dolly-04686",
          "dolly-04273",
          "dolly-08230",
          "dolly-12861",
          "dolly-01239",
          "dolly-07355",
          "dolly-12951",
          "dolly-11987",
          "dolly-03726",
          "dolly-05761",
          "dolly-05628",
          "dolly-11466",
          "dolly-04773",
          "dolly-00900",
          "dolly-01979",
          "dolly-09334",
          "dolly-13410",
          "dolly-13339",
          "dolly-08911",
          "dolly-02628",
          "dolly-07605",
          "dolly-12579",
          "dolly-07971",
          "dolly-11413",
          "dolly-13445",
          "dolly-12418",
          "dolly-07936",
          "dolly-02032",
          "dolly-09988",
          "dolly-02139",
          "dolly-08401",
          "dolly-06600",
          "dolly-11445",
          "dolly-08999",
          "dolly-01593",
          "dolly-09563",
          "dolly-06895",
          "dolly-12916",
          "dolly-02451",
          "dolly-06006",
          "dolly-06238",
          "dolly-04190",
          "dolly-06824",
          "dolly-14842",
          "dolly-05352",
          "dolly-03231",
          "dolly-08607",
          "dolly-07944",
          "dolly-04857",
          "dolly-07633",
          "dolly-11386",
          "dolly-00148",
          "dolly-02687",
          "dolly-08211",
          "dolly-01723",
          "dolly-03319",
          "dolly-11665",
          "dolly-07407",
          "dolly-09062",
          "dolly-03278",
          "dolly-04853",
          "dolly-10389",
          "dolly-07780",
          "dolly-08222",
          "dolly-09442",
          "dolly-14069",
          "dolly-05632",
          "dolly-02684",
          "dolly-10153",
          "dolly-06628",
          "dolly-03998",
          "dolly-12273",
          "dolly-13829",
          "dolly-01739",
          "dolly-02274",
          "dolly-02059",
          "dolly-05810",
          "dolly-00278",
          "dolly-12693",
          "dolly-00571",
          "dolly-05634",
          "dolly-11106",
          "dolly-00182",
          "dolly-03113",
          "dolly-01356",
          "dolly-11440",
          "dolly-09299",
          "dolly-05393",
          "dolly-13039"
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
    "kgw": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.nonrepetitive_grouped_p_values.json",
    "clean": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.nonrepetitive_grouped_p_values.json"
  },
  "ppl": {
    "enabled": false
  },
  "evaluated_at": "2026-12-15T13:15:23+08:00",
  "kgw_file": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_test.jsonl",
  "clean_file": "/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl",
  "history_document": "/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_ps_full_b8_s42/dolly_quality/wd_11_matched_ps_full_b8_s42_dolly_report.md"
}
```

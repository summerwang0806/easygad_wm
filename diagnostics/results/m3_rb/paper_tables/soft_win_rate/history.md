
## 评测记录：2026-12-26T02:01:04+08:00（20261225T180104Z_734c36d1）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/eval_suite/A_gain_n2_s42_dolly/dolly_quality/A_gain_n2_s42_dolly_dolly_test.jsonl`；SHA256 `487c837421df5c59f82829fa22625810585afe0dadc98cd7d7498410c109b665`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 48.20% | [45.00%, 51.55%] | 500/500 | 36.90% / 22.60% / 40.50% | 70.20% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n2_s42_dolly_dolly_test.a4d85c9478750a0f/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n2_s42_dolly_dolly_test.a4d85c9478750a0f/runs/20261225T180104Z_734c36d1.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9151 token。保留完整文本，实际并发与 GPU 见执行配置。

评分配置及实际执行配置：

```json
{
  "judge_configuration": {
    "model_path": "/shared/public_models/Qwen3-32B",
    "dtype": "bfloat16",
    "max_model_len": 16384,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 4096,
    "enable_chunked_prefill": true,
    "max_output_tokens": 512,
    "seed": 42,
    "temperature": 0.0,
    "enable_thinking": false,
    "bootstrap": 2000,
    "retries": 2,
    "startup_timeout": 1200
  },
  "execution_plans": [
    {
      "gpu_ids": [
        2
      ],
      "gpu_uuids": [
        "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.898,
      "estimated_per_gpu_mib": 72728.79,
      "enforce_eager": true,
      "memory_accounting": "per_instance",
      "available_per_gpu_mib": 73564.16,
      "max_num_seqs": 2,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "2",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "0",
      "max_num_batched_tokens": 4096,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n2_s42_dolly_dolly_test.a4d85c9478750a0f/workers/20261226T012737_1cd40b36/plan_00",
      "gpu_inventory": [
        {
          "index": 2,
          "uuid": "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 74394,
          "utilization": 28
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1133.762,
    "student_model_paths": [
      "/shared/wwx/EasyGAD/checkpoints/m3_ab/v1/A_gain_n2_s42_dolly/hf_model"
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
    ]
  },
  "reference_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1187.642,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_clean_s42/hf_model"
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
    ]
  },
  "rubric_sha256": "23b028957f3cb38f4dc24706108fd73156ba747fc37203dfc7d87e8ead8e61dd",
  "model_fingerprint": {
    "path": "/shared/public_models/Qwen3-32B",
    "assets": [
      {
        "name": "config.json",
        "sha256": "8034152c9180e4b08ca1f656efa7bf52e117766fc2a09c126db394a473f557a0"
      },
      {
        "name": "configuration.json",
        "sha256": "f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9"
      },
      {
        "name": "generation_config.json",
        "sha256": "90373e8a092a7abb965d3fea4671ef129bb9f4ee5a3005f0ab8a95b9716812cb"
      },
      {
        "name": "merges.txt",
        "sha256": "b8e04af9c950e393054010dcef499c3f005e803e9b2da1a09b96a26c33266eb1"
      },
      {
        "name": "model.safetensors.index.json",
        "sha256": "68e066a65be872628751f5603243a94ddf9f923340e81d245944f66f5b6a03e1"
      },
      {
        "name": "tokenizer.json",
        "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
      },
      {
        "name": "tokenizer_config.json",
        "sha256": "c27ef18dae7dccaee951f6066f71a1b35ca9ec4ff3168b097dbda7905a036324"
      },
      {
        "name": "vocab.json",
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      }
    ],
    "weight_stats": [
      {
        "name": "model-00001-of-00017.safetensors",
        "size": 3957109648,
        "mtime_ns": 1748403884759368838
      },
      {
        "name": "model-00002-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403843500367073
      },
      {
        "name": "model-00003-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403802698365327
      },
      {
        "name": "model-00004-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403764242363681
      },
      {
        "name": "model-00005-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403722468361894
      },
      {
        "name": "model-00006-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403681711360150
      },
      {
        "name": "model-00007-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403639311358336
      },
      {
        "name": "model-00008-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403582299355896
      },
      {
        "name": "model-00009-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403530985353700
      },
      {
        "name": "model-00010-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403477210351399
      },
      {
        "name": "model-00011-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403422707349067
      },
      {
        "name": "model-00012-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403367315346697
      },
      {
        "name": "model-00013-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403315147344465
      },
      {
        "name": "model-00014-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403263569342258
      },
      {
        "name": "model-00015-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403212487340072
      },
      {
        "name": "model-00016-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403157024337699
      },
      {
        "name": "model-00017-of-00017.safetensors",
        "size": 3055341992,
        "mtime_ns": 1748403103933335427
      }
    ],
    "weight_contents_hashed": false,
    "software": {
      "python": "3.10.21",
      "torch": "2.6.0",
      "transformers": "4.51.3",
      "tokenizers": "0.21.4",
      "vllm": "0.8.5"
    }
  },
  "context_adjustment": {
    "base_protocol_sha256": "8f373c6ed6d7fe516432003bc5388171002acb5f8a3d813bfcffd2b2d7f194ac",
    "base_window": 8192,
    "required_model_len": 9151,
    "max_model_len": 16384,
    "selected_at": "2026-12-26T01:27:37+08:00"
  }
}
```

## 评测记录：2026-12-26T02:59:35+08:00（20261225T185935Z_f67eb20f）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/eval_suite/RB_cross_n2_s42_dolly/dolly_quality/RB_cross_n2_s42_dolly_dolly_test.jsonl`；SHA256 `6503753431146bee4faa7bf084217d4afe2acb6bdd9b60649ec1f2faf4b1759f`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 48.15% | [44.85%, 51.45%] | 500/500 | 36.30% / 23.70% / 40.00% | 70.60% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n2_s42_dolly_dolly_test.4df3c7a26a28d334/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n2_s42_dolly_dolly_test.4df3c7a26a28d334/runs/20261225T185935Z_f67eb20f.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9167 token。保留完整文本，实际并发与 GPU 见执行配置。

评分配置及实际执行配置：

```json
{
  "judge_configuration": {
    "model_path": "/shared/public_models/Qwen3-32B",
    "dtype": "bfloat16",
    "max_model_len": 16384,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 4096,
    "enable_chunked_prefill": true,
    "max_output_tokens": 512,
    "seed": 42,
    "temperature": 0.0,
    "enable_thinking": false,
    "bootstrap": 2000,
    "retries": 2,
    "startup_timeout": 1200
  },
  "execution_plans": [
    {
      "gpu_ids": [
        2
      ],
      "gpu_uuids": [
        "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.914,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "per_instance",
      "available_per_gpu_mib": 74874.88,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "2",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "0",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n2_s42_dolly_dolly_test.4df3c7a26a28d334/workers/20261226T020226_6d1c11c4/plan_01",
      "gpu_inventory": [
        {
          "index": 2,
          "uuid": "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 75704,
          "utilization": 29
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1110.906,
    "student_model_paths": [
      "/shared/wwx/EasyGAD/checkpoints/m3_rb/v1/RB_cross_n2_s42_dolly/hf_model"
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
    ]
  },
  "reference_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1187.642,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_clean_s42/hf_model"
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
    ]
  },
  "rubric_sha256": "23b028957f3cb38f4dc24706108fd73156ba747fc37203dfc7d87e8ead8e61dd",
  "model_fingerprint": {
    "path": "/shared/public_models/Qwen3-32B",
    "assets": [
      {
        "name": "config.json",
        "sha256": "8034152c9180e4b08ca1f656efa7bf52e117766fc2a09c126db394a473f557a0"
      },
      {
        "name": "configuration.json",
        "sha256": "f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9"
      },
      {
        "name": "generation_config.json",
        "sha256": "90373e8a092a7abb965d3fea4671ef129bb9f4ee5a3005f0ab8a95b9716812cb"
      },
      {
        "name": "merges.txt",
        "sha256": "b8e04af9c950e393054010dcef499c3f005e803e9b2da1a09b96a26c33266eb1"
      },
      {
        "name": "model.safetensors.index.json",
        "sha256": "68e066a65be872628751f5603243a94ddf9f923340e81d245944f66f5b6a03e1"
      },
      {
        "name": "tokenizer.json",
        "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
      },
      {
        "name": "tokenizer_config.json",
        "sha256": "c27ef18dae7dccaee951f6066f71a1b35ca9ec4ff3168b097dbda7905a036324"
      },
      {
        "name": "vocab.json",
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      }
    ],
    "weight_stats": [
      {
        "name": "model-00001-of-00017.safetensors",
        "size": 3957109648,
        "mtime_ns": 1748403884759368838
      },
      {
        "name": "model-00002-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403843500367073
      },
      {
        "name": "model-00003-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403802698365327
      },
      {
        "name": "model-00004-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403764242363681
      },
      {
        "name": "model-00005-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403722468361894
      },
      {
        "name": "model-00006-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403681711360150
      },
      {
        "name": "model-00007-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403639311358336
      },
      {
        "name": "model-00008-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403582299355896
      },
      {
        "name": "model-00009-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403530985353700
      },
      {
        "name": "model-00010-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403477210351399
      },
      {
        "name": "model-00011-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403422707349067
      },
      {
        "name": "model-00012-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403367315346697
      },
      {
        "name": "model-00013-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403315147344465
      },
      {
        "name": "model-00014-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403263569342258
      },
      {
        "name": "model-00015-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403212487340072
      },
      {
        "name": "model-00016-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403157024337699
      },
      {
        "name": "model-00017-of-00017.safetensors",
        "size": 3055341992,
        "mtime_ns": 1748403103933335427
      }
    ],
    "weight_contents_hashed": false,
    "software": {
      "python": "3.10.21",
      "torch": "2.6.0",
      "transformers": "4.51.3",
      "tokenizers": "0.21.4",
      "vllm": "0.8.5"
    }
  },
  "context_adjustment": {
    "base_protocol_sha256": "4b04885cf478a0dfc49dc87c1805e4228c45e9877ecd2f3d40da8c397ccfbf90",
    "base_window": 8192,
    "required_model_len": 9167,
    "max_model_len": 16384,
    "selected_at": "2026-12-26T02:02:25+08:00"
  }
}
```

## 评测记录：2026-12-26T03:40:29+08:00（20261225T194029Z_9b447cb2）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/eval_suite/A_gain_n3_s42_dolly/dolly_quality/A_gain_n3_s42_dolly_dolly_test.jsonl`；SHA256 `45dbfea8ff080ab51b3835b91fd947756242c376dfdbf3455d1fb0ecaf002d36`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 44.40% | [41.20%, 47.45%] | 500/500 | 32.90% / 23.00% / 44.10% | 68.20% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n3_s42_dolly_dolly_test.4c914bb54ea244c3/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n3_s42_dolly_dolly_test.4c914bb54ea244c3/runs/20261225T194029Z_9b447cb2.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9166 token。保留完整文本，实际并发与 GPU 见执行配置。

评分配置及实际执行配置：

```json
{
  "judge_configuration": {
    "model_path": "/shared/public_models/Qwen3-32B",
    "dtype": "bfloat16",
    "max_model_len": 16384,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 4096,
    "enable_chunked_prefill": true,
    "max_output_tokens": 512,
    "seed": 42,
    "temperature": 0.0,
    "enable_thinking": false,
    "bootstrap": 2000,
    "retries": 2,
    "startup_timeout": 1200
  },
  "execution_plans": [
    {
      "gpu_ids": [
        2
      ],
      "gpu_uuids": [
        "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.93,
      "estimated_per_gpu_mib": 72728.79,
      "enforce_eager": true,
      "memory_accounting": "per_instance",
      "available_per_gpu_mib": 76185.6,
      "max_num_seqs": 2,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "2",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "0",
      "max_num_batched_tokens": 4096,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n3_s42_dolly_dolly_test.4c914bb54ea244c3/workers/20261226T030206_a04d1d8b/plan_00",
      "gpu_inventory": [
        {
          "index": 2,
          "uuid": "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 77988,
          "utilization": 16
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1214.094,
    "student_model_paths": [
      "/shared/wwx/EasyGAD/checkpoints/m3_ab/v1/A_gain_n3_s42_dolly/hf_model"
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
    ]
  },
  "reference_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1187.642,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_clean_s42/hf_model"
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
    ]
  },
  "rubric_sha256": "23b028957f3cb38f4dc24706108fd73156ba747fc37203dfc7d87e8ead8e61dd",
  "model_fingerprint": {
    "path": "/shared/public_models/Qwen3-32B",
    "assets": [
      {
        "name": "config.json",
        "sha256": "8034152c9180e4b08ca1f656efa7bf52e117766fc2a09c126db394a473f557a0"
      },
      {
        "name": "configuration.json",
        "sha256": "f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9"
      },
      {
        "name": "generation_config.json",
        "sha256": "90373e8a092a7abb965d3fea4671ef129bb9f4ee5a3005f0ab8a95b9716812cb"
      },
      {
        "name": "merges.txt",
        "sha256": "b8e04af9c950e393054010dcef499c3f005e803e9b2da1a09b96a26c33266eb1"
      },
      {
        "name": "model.safetensors.index.json",
        "sha256": "68e066a65be872628751f5603243a94ddf9f923340e81d245944f66f5b6a03e1"
      },
      {
        "name": "tokenizer.json",
        "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
      },
      {
        "name": "tokenizer_config.json",
        "sha256": "c27ef18dae7dccaee951f6066f71a1b35ca9ec4ff3168b097dbda7905a036324"
      },
      {
        "name": "vocab.json",
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      }
    ],
    "weight_stats": [
      {
        "name": "model-00001-of-00017.safetensors",
        "size": 3957109648,
        "mtime_ns": 1748403884759368838
      },
      {
        "name": "model-00002-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403843500367073
      },
      {
        "name": "model-00003-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403802698365327
      },
      {
        "name": "model-00004-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403764242363681
      },
      {
        "name": "model-00005-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403722468361894
      },
      {
        "name": "model-00006-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403681711360150
      },
      {
        "name": "model-00007-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403639311358336
      },
      {
        "name": "model-00008-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403582299355896
      },
      {
        "name": "model-00009-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403530985353700
      },
      {
        "name": "model-00010-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403477210351399
      },
      {
        "name": "model-00011-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403422707349067
      },
      {
        "name": "model-00012-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403367315346697
      },
      {
        "name": "model-00013-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403315147344465
      },
      {
        "name": "model-00014-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403263569342258
      },
      {
        "name": "model-00015-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403212487340072
      },
      {
        "name": "model-00016-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403157024337699
      },
      {
        "name": "model-00017-of-00017.safetensors",
        "size": 3055341992,
        "mtime_ns": 1748403103933335427
      }
    ],
    "weight_contents_hashed": false,
    "software": {
      "python": "3.10.21",
      "torch": "2.6.0",
      "transformers": "4.51.3",
      "tokenizers": "0.21.4",
      "vllm": "0.8.5"
    }
  },
  "context_adjustment": {
    "base_protocol_sha256": "e389efe203664cf9718e709321e17dbcab48c158caacefb3250f7d4c0b2fd76a",
    "base_window": 8192,
    "required_model_len": 9166,
    "max_model_len": 16384,
    "selected_at": "2026-12-26T03:02:06+08:00"
  }
}
```

## 评测记录：2026-12-26T04:19:17+08:00（20261225T201917Z_ef33aa01）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/eval_suite/A_gain_n1_s42_dolly/dolly_quality/A_gain_n1_s42_dolly_dolly_test.jsonl`；SHA256 `fa0ed63a6111affb2f313812a450c3cce795e3e5b81db1610ed59855050fd196`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 47.25% | [44.15%, 50.50%] | 500/500 | 34.80% / 24.90% / 40.30% | 69.80% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n1_s42_dolly_dolly_test.20813066ff0f8580/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n1_s42_dolly_dolly_test.20813066ff0f8580/runs/20261225T201917Z_ef33aa01.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9150 token。保留完整文本，实际并发与 GPU 见执行配置。

评分配置及实际执行配置：

```json
{
  "judge_configuration": {
    "model_path": "/shared/public_models/Qwen3-32B",
    "dtype": "bfloat16",
    "max_model_len": 16384,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 4096,
    "enable_chunked_prefill": true,
    "max_output_tokens": 512,
    "seed": 42,
    "temperature": 0.0,
    "enable_thinking": false,
    "bootstrap": 2000,
    "retries": 2,
    "startup_timeout": 1200
  },
  "execution_plans": [
    {
      "gpu_ids": [
        2
      ],
      "gpu_uuids": [
        "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.93,
      "estimated_per_gpu_mib": 72728.79,
      "enforce_eager": true,
      "memory_accounting": "per_instance",
      "available_per_gpu_mib": 76185.6,
      "max_num_seqs": 2,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "2",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "0",
      "max_num_batched_tokens": 4096,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/A_gain_n1_s42_dolly_dolly_test.20813066ff0f8580/workers/20261226T034036_0065ecfc/plan_00",
      "gpu_inventory": [
        {
          "index": 2,
          "uuid": "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 77988,
          "utilization": 16
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1079.244,
    "student_model_paths": [
      "/shared/wwx/EasyGAD/checkpoints/m3_ab/v1/A_gain_n1_s42_dolly/hf_model"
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
    ]
  },
  "reference_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1187.642,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_clean_s42/hf_model"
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
    ]
  },
  "rubric_sha256": "23b028957f3cb38f4dc24706108fd73156ba747fc37203dfc7d87e8ead8e61dd",
  "model_fingerprint": {
    "path": "/shared/public_models/Qwen3-32B",
    "assets": [
      {
        "name": "config.json",
        "sha256": "8034152c9180e4b08ca1f656efa7bf52e117766fc2a09c126db394a473f557a0"
      },
      {
        "name": "configuration.json",
        "sha256": "f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9"
      },
      {
        "name": "generation_config.json",
        "sha256": "90373e8a092a7abb965d3fea4671ef129bb9f4ee5a3005f0ab8a95b9716812cb"
      },
      {
        "name": "merges.txt",
        "sha256": "b8e04af9c950e393054010dcef499c3f005e803e9b2da1a09b96a26c33266eb1"
      },
      {
        "name": "model.safetensors.index.json",
        "sha256": "68e066a65be872628751f5603243a94ddf9f923340e81d245944f66f5b6a03e1"
      },
      {
        "name": "tokenizer.json",
        "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
      },
      {
        "name": "tokenizer_config.json",
        "sha256": "c27ef18dae7dccaee951f6066f71a1b35ca9ec4ff3168b097dbda7905a036324"
      },
      {
        "name": "vocab.json",
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      }
    ],
    "weight_stats": [
      {
        "name": "model-00001-of-00017.safetensors",
        "size": 3957109648,
        "mtime_ns": 1748403884759368838
      },
      {
        "name": "model-00002-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403843500367073
      },
      {
        "name": "model-00003-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403802698365327
      },
      {
        "name": "model-00004-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403764242363681
      },
      {
        "name": "model-00005-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403722468361894
      },
      {
        "name": "model-00006-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403681711360150
      },
      {
        "name": "model-00007-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403639311358336
      },
      {
        "name": "model-00008-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403582299355896
      },
      {
        "name": "model-00009-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403530985353700
      },
      {
        "name": "model-00010-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403477210351399
      },
      {
        "name": "model-00011-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403422707349067
      },
      {
        "name": "model-00012-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403367315346697
      },
      {
        "name": "model-00013-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403315147344465
      },
      {
        "name": "model-00014-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403263569342258
      },
      {
        "name": "model-00015-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403212487340072
      },
      {
        "name": "model-00016-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403157024337699
      },
      {
        "name": "model-00017-of-00017.safetensors",
        "size": 3055341992,
        "mtime_ns": 1748403103933335427
      }
    ],
    "weight_contents_hashed": false,
    "software": {
      "python": "3.10.21",
      "torch": "2.6.0",
      "transformers": "4.51.3",
      "tokenizers": "0.21.4",
      "vllm": "0.8.5"
    }
  },
  "context_adjustment": {
    "base_protocol_sha256": "cbeb069baa2bc59e794ee54f004e745f4337d5607722de0a82855ec4bdd8d03d",
    "base_window": 8192,
    "required_model_len": 9150,
    "max_model_len": 16384,
    "selected_at": "2026-12-26T03:40:36+08:00"
  }
}
```

## 评测记录：2026-12-26T05:17:33+08:00（20261225T211733Z_73940d95）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/eval_suite/RB_cross_n1_s42_dolly/dolly_quality/RB_cross_n1_s42_dolly_dolly_test.jsonl`；SHA256 `c1e82296b1136cda662e471a9ea90a0c7c999428bfe314becdeb1af98a9f119b`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 49.80% | [46.60%, 52.95%] | 500/500 | 37.50% / 24.60% / 37.90% | 69.80% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n1_s42_dolly_dolly_test.d43cbf0c0e417635/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n1_s42_dolly_dolly_test.d43cbf0c0e417635/runs/20261225T211733Z_73940d95.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9171 token。保留完整文本，实际并发与 GPU 见执行配置。

评分配置及实际执行配置：

```json
{
  "judge_configuration": {
    "model_path": "/shared/public_models/Qwen3-32B",
    "dtype": "bfloat16",
    "max_model_len": 16384,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 4096,
    "enable_chunked_prefill": true,
    "max_output_tokens": 512,
    "seed": 42,
    "temperature": 0.0,
    "enable_thinking": false,
    "bootstrap": 2000,
    "retries": 2,
    "startup_timeout": 1200
  },
  "execution_plans": [
    {
      "gpu_ids": [
        2
      ],
      "gpu_uuids": [
        "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.88,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "per_instance",
      "available_per_gpu_mib": 72089.6,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "2",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "0",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n1_s42_dolly_dolly_test.d43cbf0c0e417635/workers/20261226T041924_ff927968/plan_00",
      "gpu_inventory": [
        {
          "index": 2,
          "uuid": "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 72976,
          "utilization": 61
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1094.484,
    "student_model_paths": [
      "/shared/wwx/EasyGAD/checkpoints/m3_rb/v1/RB_cross_n1_s42_dolly/hf_model"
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
    ]
  },
  "reference_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1187.642,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_clean_s42/hf_model"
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
    ]
  },
  "rubric_sha256": "23b028957f3cb38f4dc24706108fd73156ba747fc37203dfc7d87e8ead8e61dd",
  "model_fingerprint": {
    "path": "/shared/public_models/Qwen3-32B",
    "assets": [
      {
        "name": "config.json",
        "sha256": "8034152c9180e4b08ca1f656efa7bf52e117766fc2a09c126db394a473f557a0"
      },
      {
        "name": "configuration.json",
        "sha256": "f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9"
      },
      {
        "name": "generation_config.json",
        "sha256": "90373e8a092a7abb965d3fea4671ef129bb9f4ee5a3005f0ab8a95b9716812cb"
      },
      {
        "name": "merges.txt",
        "sha256": "b8e04af9c950e393054010dcef499c3f005e803e9b2da1a09b96a26c33266eb1"
      },
      {
        "name": "model.safetensors.index.json",
        "sha256": "68e066a65be872628751f5603243a94ddf9f923340e81d245944f66f5b6a03e1"
      },
      {
        "name": "tokenizer.json",
        "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
      },
      {
        "name": "tokenizer_config.json",
        "sha256": "c27ef18dae7dccaee951f6066f71a1b35ca9ec4ff3168b097dbda7905a036324"
      },
      {
        "name": "vocab.json",
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      }
    ],
    "weight_stats": [
      {
        "name": "model-00001-of-00017.safetensors",
        "size": 3957109648,
        "mtime_ns": 1748403884759368838
      },
      {
        "name": "model-00002-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403843500367073
      },
      {
        "name": "model-00003-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403802698365327
      },
      {
        "name": "model-00004-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403764242363681
      },
      {
        "name": "model-00005-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403722468361894
      },
      {
        "name": "model-00006-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403681711360150
      },
      {
        "name": "model-00007-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403639311358336
      },
      {
        "name": "model-00008-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403582299355896
      },
      {
        "name": "model-00009-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403530985353700
      },
      {
        "name": "model-00010-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403477210351399
      },
      {
        "name": "model-00011-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403422707349067
      },
      {
        "name": "model-00012-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403367315346697
      },
      {
        "name": "model-00013-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403315147344465
      },
      {
        "name": "model-00014-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403263569342258
      },
      {
        "name": "model-00015-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403212487340072
      },
      {
        "name": "model-00016-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403157024337699
      },
      {
        "name": "model-00017-of-00017.safetensors",
        "size": 3055341992,
        "mtime_ns": 1748403103933335427
      }
    ],
    "weight_contents_hashed": false,
    "software": {
      "python": "3.10.21",
      "torch": "2.6.0",
      "transformers": "4.51.3",
      "tokenizers": "0.21.4",
      "vllm": "0.8.5"
    }
  },
  "context_adjustment": {
    "base_protocol_sha256": "b1a86f9ab441c16fb5e1194006a3a50d1dd588903b3692fe3562aed7b6bac51a",
    "base_window": 8192,
    "required_model_len": 9171,
    "max_model_len": 16384,
    "selected_at": "2026-12-26T04:19:23+08:00"
  }
}
```

## 评测记录：2026-12-26T05:55:43+08:00（20261225T215543Z_2b588e6e）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/eval_suite/RB_cross_n3_s42_dolly/dolly_quality/RB_cross_n3_s42_dolly_dolly_test.jsonl`；SHA256 `81cc1a72b28e8674c102d47b106781ac441b77bc02cab26bfdd061001f790937`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 49.00% | [45.60%, 52.30%] | 500/500 | 38.10% / 21.80% / 40.10% | 69.60% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n3_s42_dolly_dolly_test.06524be5ed0af99c/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n3_s42_dolly_dolly_test.06524be5ed0af99c/runs/20261225T215543Z_2b588e6e.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9174 token。保留完整文本，实际并发与 GPU 见执行配置。

评分配置及实际执行配置：

```json
{
  "judge_configuration": {
    "model_path": "/shared/public_models/Qwen3-32B",
    "dtype": "bfloat16",
    "max_model_len": 16384,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 4096,
    "enable_chunked_prefill": true,
    "max_output_tokens": 512,
    "seed": 42,
    "temperature": 0.0,
    "enable_thinking": false,
    "bootstrap": 2000,
    "retries": 2,
    "startup_timeout": 1200
  },
  "execution_plans": [
    {
      "gpu_ids": [
        2
      ],
      "gpu_uuids": [
        "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.93,
      "estimated_per_gpu_mib": 72728.79,
      "enforce_eager": true,
      "memory_accounting": "per_instance",
      "available_per_gpu_mib": 76185.6,
      "max_num_seqs": 2,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "2",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "0",
      "max_num_batched_tokens": 4096,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/RB_cross_n3_s42_dolly_dolly_test.06524be5ed0af99c/workers/20261226T051739_5e8784dd/plan_00",
      "gpu_inventory": [
        {
          "index": 2,
          "uuid": "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 77566,
          "utilization": 16
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1123.47,
    "student_model_paths": [
      "/shared/wwx/EasyGAD/checkpoints/m3_rb/v1/RB_cross_n3_s42_dolly/hf_model"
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
    ]
  },
  "reference_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1187.642,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_clean_s42/hf_model"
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
    ]
  },
  "rubric_sha256": "23b028957f3cb38f4dc24706108fd73156ba747fc37203dfc7d87e8ead8e61dd",
  "model_fingerprint": {
    "path": "/shared/public_models/Qwen3-32B",
    "assets": [
      {
        "name": "config.json",
        "sha256": "8034152c9180e4b08ca1f656efa7bf52e117766fc2a09c126db394a473f557a0"
      },
      {
        "name": "configuration.json",
        "sha256": "f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9"
      },
      {
        "name": "generation_config.json",
        "sha256": "90373e8a092a7abb965d3fea4671ef129bb9f4ee5a3005f0ab8a95b9716812cb"
      },
      {
        "name": "merges.txt",
        "sha256": "b8e04af9c950e393054010dcef499c3f005e803e9b2da1a09b96a26c33266eb1"
      },
      {
        "name": "model.safetensors.index.json",
        "sha256": "68e066a65be872628751f5603243a94ddf9f923340e81d245944f66f5b6a03e1"
      },
      {
        "name": "tokenizer.json",
        "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
      },
      {
        "name": "tokenizer_config.json",
        "sha256": "c27ef18dae7dccaee951f6066f71a1b35ca9ec4ff3168b097dbda7905a036324"
      },
      {
        "name": "vocab.json",
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      }
    ],
    "weight_stats": [
      {
        "name": "model-00001-of-00017.safetensors",
        "size": 3957109648,
        "mtime_ns": 1748403884759368838
      },
      {
        "name": "model-00002-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403843500367073
      },
      {
        "name": "model-00003-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403802698365327
      },
      {
        "name": "model-00004-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403764242363681
      },
      {
        "name": "model-00005-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403722468361894
      },
      {
        "name": "model-00006-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403681711360150
      },
      {
        "name": "model-00007-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403639311358336
      },
      {
        "name": "model-00008-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403582299355896
      },
      {
        "name": "model-00009-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403530985353700
      },
      {
        "name": "model-00010-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403477210351399
      },
      {
        "name": "model-00011-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403422707349067
      },
      {
        "name": "model-00012-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403367315346697
      },
      {
        "name": "model-00013-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403315147344465
      },
      {
        "name": "model-00014-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403263569342258
      },
      {
        "name": "model-00015-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403212487340072
      },
      {
        "name": "model-00016-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403157024337699
      },
      {
        "name": "model-00017-of-00017.safetensors",
        "size": 3055341992,
        "mtime_ns": 1748403103933335427
      }
    ],
    "weight_contents_hashed": false,
    "software": {
      "python": "3.10.21",
      "torch": "2.6.0",
      "transformers": "4.51.3",
      "tokenizers": "0.21.4",
      "vllm": "0.8.5"
    }
  },
  "context_adjustment": {
    "base_protocol_sha256": "5fa51540d986a28fe3d6017e812e194a2a66916c4777817daee3d1e44a5753c0",
    "base_window": 8192,
    "required_model_len": 9174,
    "max_model_len": 16384,
    "selected_at": "2026-12-26T05:17:39+08:00"
  }
}
```

## 评测记录：2026-12-26T18:13:56+08:00（20261226T101356Z_a62f483c）

- 待测 JSONL：`/shared/wwx/EasyGAD/wn/wn_Qwen2.5-0.5B_gamma0.5_delta3_warmup_s2.5.jsonl`；SHA256 `3db073479616b32eeb1375fa57d47b7ff57fa88c4bad6f10b1e1b6bffee127fd`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 33.35% | [30.30%, 36.65%] | 500/500 | 23.70% / 19.30% / 57.00% | 72.40% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/wn_Qwen2.5-0.5B_gamma0.5_delta3_warmup_s2.5.bb2d01ca1f9a837b/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/wn_Qwen2.5-0.5B_gamma0.5_delta3_warmup_s2.5.bb2d01ca1f9a837b/runs/20261226T101356Z_a62f483c.json`。

评分配置及实际执行配置：

```json
{
  "judge_configuration": {
    "model_path": "/shared/public_models/Qwen3-32B",
    "dtype": "bfloat16",
    "max_model_len": 8192,
    "max_num_seqs": 2,
    "max_num_batched_tokens": 4096,
    "enable_chunked_prefill": true,
    "max_output_tokens": 512,
    "seed": 42,
    "temperature": 0.0,
    "enable_thinking": false,
    "bootstrap": 2000,
    "retries": 2,
    "startup_timeout": 1200
  },
  "execution_plans": [
    {
      "gpu_ids": [
        2
      ],
      "gpu_uuids": [
        "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71843.6,
      "max_num_seqs": 2,
      "max_model_len": 8192,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "2",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 4096,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/m3_rb/paper_tables/soft_win_rate/wn_Qwen2.5-0.5B_gamma0.5_delta3_warmup_s2.5.bb2d01ca1f9a837b/workers/20261226T171427_a59b8872/plan_00",
      "gpu_inventory": [
        {
          "index": 2,
          "uuid": "GPU-f5d33cf7-aad0-b87c-d71f-1086b8cd56b6",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73482,
          "utilization": 100
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1552.27,
    "student_model_paths": [
      "/shared/wwx/EasyGAD/checkpoints/te_old_st_Qwen2.5-0.5B_gamma0.5_delta3_new/warmup/global_step_1813/actor/huggingface"
    ],
    "generation_configurations": [
      {
        "configuration": {
          "kgw_enabled_during_generation": false,
          "max_new_tokens": 1536,
          "max_prompt_tokens": 6144,
          "prompt_truncated": false,
          "temperature": 0.7,
          "top_p": 0.9,
          "wn_enabled_during_generation": true
        },
        "samples": 500
      }
    ]
  },
  "reference_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1187.642,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_clean_s42/hf_model"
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
    ]
  },
  "rubric_sha256": "23b028957f3cb38f4dc24706108fd73156ba747fc37203dfc7d87e8ead8e61dd",
  "model_fingerprint": {
    "path": "/shared/public_models/Qwen3-32B",
    "assets": [
      {
        "name": "config.json",
        "sha256": "8034152c9180e4b08ca1f656efa7bf52e117766fc2a09c126db394a473f557a0"
      },
      {
        "name": "configuration.json",
        "sha256": "f888421726665e8a84b738eed42a64875aed79de8be7daade851ac8bf4c0cef9"
      },
      {
        "name": "generation_config.json",
        "sha256": "90373e8a092a7abb965d3fea4671ef129bb9f4ee5a3005f0ab8a95b9716812cb"
      },
      {
        "name": "merges.txt",
        "sha256": "b8e04af9c950e393054010dcef499c3f005e803e9b2da1a09b96a26c33266eb1"
      },
      {
        "name": "model.safetensors.index.json",
        "sha256": "68e066a65be872628751f5603243a94ddf9f923340e81d245944f66f5b6a03e1"
      },
      {
        "name": "tokenizer.json",
        "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
      },
      {
        "name": "tokenizer_config.json",
        "sha256": "c27ef18dae7dccaee951f6066f71a1b35ca9ec4ff3168b097dbda7905a036324"
      },
      {
        "name": "vocab.json",
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
      }
    ],
    "weight_stats": [
      {
        "name": "model-00001-of-00017.safetensors",
        "size": 3957109648,
        "mtime_ns": 1748403884759368838
      },
      {
        "name": "model-00002-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403843500367073
      },
      {
        "name": "model-00003-of-00017.safetensors",
        "size": 3900791760,
        "mtime_ns": 1748403802698365327
      },
      {
        "name": "model-00004-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403764242363681
      },
      {
        "name": "model-00005-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403722468361894
      },
      {
        "name": "model-00006-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403681711360150
      },
      {
        "name": "model-00007-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403639311358336
      },
      {
        "name": "model-00008-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403582299355896
      },
      {
        "name": "model-00009-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403530985353700
      },
      {
        "name": "model-00010-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403477210351399
      },
      {
        "name": "model-00011-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403422707349067
      },
      {
        "name": "model-00012-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403367315346697
      },
      {
        "name": "model-00013-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403315147344465
      },
      {
        "name": "model-00014-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403263569342258
      },
      {
        "name": "model-00015-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403212487340072
      },
      {
        "name": "model-00016-of-00017.safetensors",
        "size": 3900791800,
        "mtime_ns": 1748403157024337699
      },
      {
        "name": "model-00017-of-00017.safetensors",
        "size": 3055341992,
        "mtime_ns": 1748403103933335427
      }
    ],
    "weight_contents_hashed": false,
    "software": {
      "python": "3.10.21",
      "torch": "2.6.0",
      "transformers": "4.51.3",
      "tokenizers": "0.21.4",
      "vllm": "0.8.5"
    }
  },
  "context_adjustment": null
}
```

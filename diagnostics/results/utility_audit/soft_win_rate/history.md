
## 评测记录：2026-12-21T17:16:38+08:00（20261221T091638Z_11dd834f）

- 待测 JSONL：`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| N/A | N/A | 0/500 | N/A / N/A / N/A | N/A | 0/0 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 0.00%；本次完整评测：False；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.1d7b9c2396714f38/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.1d7b9c2396714f38/runs/20261221T091638Z_11dd834f.json`。

**本次未完成：No visible GPU combination has enough free VRAM; existing processes were not stopped** 成功判断已缓存，重新运行可续跑。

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
  "execution_plans": [],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1342.654,
    "student_model_paths": [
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

## 评测记录：2026-12-22T04:36:07+08:00（20261221T203607Z_8ae9b690）

- 待测 JSONL：`/shared/wwx/EasyGAD/wm_test/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.jsonl`；SHA256 `8bb2415a6af88a3cfc96f417dad1f00514b84bd0b6b90c3dfebb423044b01a13`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 34.95% | [31.55%, 38.40%] | 500/500 | 27.60% / 14.70% / 57.70% | 78.20% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.19dcbfc70650c460/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.19dcbfc70650c460/runs/20261221T203607Z_8ae9b690.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9149 token。保留完整文本，实际并发与 GPU 见执行配置。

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
        1
      ],
      "gpu_uuids": [
        "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71805.6,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "1",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/base_qwen2_5_0_5b_dolly15k_test_gamma0.5.19dcbfc70650c460/workers/20261222T035211_db63c07a/plan_00",
      "gpu_inventory": [
        {
          "index": 1,
          "uuid": "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73444,
          "utilization": 0
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1342.654,
    "student_model_paths": [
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
    "base_protocol_sha256": "1d7b9c2396714f38585550bea109a6ff5ee7c25404651ee9d9c8ad282c7f89bf",
    "base_window": 8192,
    "required_model_len": 9149,
    "max_model_len": 16384,
    "selected_at": "2026-12-22T03:52:11+08:00"
  }
}
```

## 评测记录：2026-12-22T05:20:26+08:00（20261221T212026Z_ae963852）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_vanilla_s42/dolly_quality/sft_u_vanilla_s42_dolly_test.jsonl`；SHA256 `58973644e847790aacb336923ae2c4010990cf108acae2059bd5f42d4447988e`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 49.00% | [45.90%, 52.10%] | 500/500 | 35.90% / 26.20% / 37.90% | 68.00% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_vanilla_s42_dolly_test.a54a6854ed19bc0d/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_vanilla_s42_dolly_test.a54a6854ed19bc0d/runs/20261221T212026Z_ae963852.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9133 token。保留完整文本，实际并发与 GPU 见执行配置。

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
        1
      ],
      "gpu_uuids": [
        "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71805.6,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "1",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_vanilla_s42_dolly_test.a54a6854ed19bc0d/workers/20261222T043613_9bebe4a4/plan_00",
      "gpu_inventory": [
        {
          "index": 1,
          "uuid": "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73444,
          "utilization": 0
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1279.132,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_vanilla_s42/hf_model"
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
    "base_protocol_sha256": "a6c4f781f2fa1e775fcaf156c64b465e456661c2596994d8b88cc3795c7916a2",
    "base_window": 8192,
    "required_model_len": 9133,
    "max_model_len": 16384,
    "selected_at": "2026-12-22T04:36:13+08:00"
  }
}
```

## 评测记录：2026-12-22T06:04:55+08:00（20261221T220455Z_b1ccab95）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b8_k1_s42/dolly_quality/wd_11_matched_b8_k1_s42_dolly_test.jsonl`；SHA256 `9faeef920a352feb4f2f10a149cdbda50b895ac2d5ddc213a276a07ac8c66dac`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 45.85% | [42.55%, 49.15%] | 500/500 | 34.70% / 22.30% / 43.00% | 68.00% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/wd_11_matched_b8_k1_s42_dolly_test.31eb4354ea3cbf9f/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/wd_11_matched_b8_k1_s42_dolly_test.31eb4354ea3cbf9f/runs/20261221T220455Z_b1ccab95.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9179 token。保留完整文本，实际并发与 GPU 见执行配置。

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
        1
      ],
      "gpu_uuids": [
        "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71805.6,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "1",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/wd_11_matched_b8_k1_s42_dolly_test.31eb4354ea3cbf9f/workers/20261222T052032_e8164c3f/plan_00",
      "gpu_inventory": [
        {
          "index": 1,
          "uuid": "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73444,
          "utilization": 0
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1053.704,
    "student_model_paths": [
      "checkpoints/warmup_debias_matched/wd_11_matched_b8_k1_s42/hf_model"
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
    "base_protocol_sha256": "0062e26e2cf68287fd3caf0b79aae47b34d302b86f3c17b5cebb06d34ee5190c",
    "base_window": 8192,
    "required_model_len": 9179,
    "max_model_len": 16384,
    "selected_at": "2026-12-22T05:20:32+08:00"
  }
}
```

## 评测记录：2026-12-22T06:50:03+08:00（20261221T225003Z_33fd68ba）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/matched_distillation/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42/dolly_quality/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42_dolly_test.jsonl`；SHA256 `464e4a0c842a2c75263d93d94d10566d9e1f2b40ad55740d6d1ea197ed46e81c`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 48.20% | [45.15%, 51.50%] | 500/500 | 35.50% / 25.40% / 39.10% | 69.40% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42_dolly_test.358de1a03a920e03/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42_dolly_test.358de1a03a920e03/runs/20261221T225003Z_33fd68ba.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9133 token。保留完整文本，实际并发与 GPU 见执行配置。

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
        1
      ],
      "gpu_uuids": [
        "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71805.6,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "1",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42_dolly_test.358de1a03a920e03/workers/20261222T060501_21876d1f/plan_00",
      "gpu_inventory": [
        {
          "index": 1,
          "uuid": "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73444,
          "utilization": 0
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1106.36,
    "student_model_paths": [
      "checkpoints/warmup_debias_matched/wd_11_matched_b16_k4_pool256_lr1.5e-6_s42/hf_model"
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
    "base_protocol_sha256": "fa9a39f39ddea4707a54da1f92aeda7617c3a9eb0a112825766af86ecb64e512",
    "base_window": 8192,
    "required_model_len": 9133,
    "max_model_len": 16384,
    "selected_at": "2026-12-22T06:05:01+08:00"
  }
}
```

## 评测记录：2026-12-22T07:41:15+08:00（20261221T234115Z_c16e1969）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/dolly/n2_matched_p2_b16_p1024_s42/n2_matched_p2_b16_p1024_s42_dolly_test.jsonl`；SHA256 `14d47d62c546b34247cbc831803d4082d57f1ed8daba47bf2d8162733e2f6f7b`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 46.10% | [42.90%, 49.25%] | 500/500 | 35.00% / 22.20% / 42.80% | 68.60% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/n2_matched_p2_b16_p1024_s42_dolly_test.80f117215aa6690f/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/n2_matched_p2_b16_p1024_s42_dolly_test.80f117215aa6690f/runs/20261221T234115Z_c16e1969.json`。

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
        1
      ],
      "gpu_uuids": [
        "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71805.6,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "1",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/n2_matched_p2_b16_p1024_s42_dolly_test.80f117215aa6690f/workers/20261222T065509_e079b6f3/plan_00",
      "gpu_inventory": [
        {
          "index": 1,
          "uuid": "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73444,
          "utilization": 0
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1226.228,
    "student_model_paths": [
      "checkpoints/warmup_debias_ngram/n2_matched_p2_b16_p1024_s42/hf_model"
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
    "base_protocol_sha256": "048c213434510f2dcc0f11be6c0765d57fbfdb57af85071277161da5b49af074",
    "base_window": 8192,
    "required_model_len": 9151,
    "max_model_len": 16384,
    "selected_at": "2026-12-22T06:55:09+08:00"
  }
}
```

## 评测记录：2026-12-22T08:24:26+08:00（20261222T002426Z_69d806a4）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/dolly/n3_matched_p3_b16_p2048_s42/n3_matched_p3_b16_p2048_s42_dolly_test.jsonl`；SHA256 `952fecc6058f332a21f676953c8f0811ad26bd35d0f6c1ecde34b7ba358700b3`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 45.95% | [42.55%, 49.40%] | 500/500 | 35.40% / 21.10% / 43.50% | 69.80% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/n3_matched_p3_b16_p2048_s42_dolly_test.48ee76eb8293e3c2/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/n3_matched_p3_b16_p2048_s42_dolly_test.48ee76eb8293e3c2/runs/20261222T002426Z_69d806a4.json`。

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
        1
      ],
      "gpu_uuids": [
        "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71805.6,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "1",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/n3_matched_p3_b16_p2048_s42_dolly_test.48ee76eb8293e3c2/workers/20261222T074120_098831f9/plan_00",
      "gpu_inventory": [
        {
          "index": 1,
          "uuid": "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73444,
          "utilization": 0
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 909.538,
    "student_model_paths": [
      "checkpoints/warmup_debias_ngram/n3_matched_p3_b16_p2048_s42/hf_model"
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
    "base_protocol_sha256": "052b6f0410efb3c9308b8a26884a2ae809b729d876e90bdb672a69cc0287fd92",
    "base_window": 8192,
    "required_model_len": 9151,
    "max_model_len": 16384,
    "selected_at": "2026-12-22T07:41:20+08:00"
  }
}
```

## 评测记录：2026-12-22T09:09:44+08:00（20261222T010944Z_c31f7414）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_tp_s42/dolly_quality/sft_u_tp_s42_dolly_test.jsonl`；SHA256 `b0dc98e4c9b38bac6ef502513b5e75b3c4c397803f0ef3d05e83478ef605385d`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 27.80% | [24.75%, 31.15%] | 500/500 | 20.70% / 14.20% / 65.10% | 77.60% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_tp_s42_dolly_test.0c1dbeabe1b30444/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_tp_s42_dolly_test.0c1dbeabe1b30444/runs/20261222T010944Z_c31f7414.json`。

自动窗口调整：8192 → 16384 token；已发现的输入及输出预留至少需要 9131 token。保留完整文本，实际并发与 GPU 见执行配置。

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
        1
      ],
      "gpu_uuids": [
        "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71805.6,
      "max_num_seqs": 1,
      "max_model_len": 16384,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "1",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 1024,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_tp_s42_dolly_test.0c1dbeabe1b30444/workers/20261222T082432_499b0cfc/plan_00",
      "gpu_inventory": [
        {
          "index": 1,
          "uuid": "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73444,
          "utilization": 0
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 2274.916,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_tp_s42/hf_model"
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
    "base_protocol_sha256": "3dcda1ee1a8438bf93edcd7b8fa43e41cbdb61876d876cffda1af032bce7453d",
    "base_window": 8192,
    "required_model_len": 9131,
    "max_model_len": 16384,
    "selected_at": "2026-12-22T08:24:32+08:00"
  }
}
```

## 评测记录：2026-12-22T09:38:37+08:00（20261222T013837Z_8da2b3a3）

- 待测 JSONL：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_up_dipper_s42/dolly_quality/sft_u_up_dipper_s42_dolly_test.jsonl`；SHA256 `bc806f85b10839cc42fd306189f89bc3798b3ec43179c4881645ccea080256cd`
- 固定 Clean-KD 参照：`/shared/wwx/EasyGAD/diagnostics/results/unified_sft/sft_u_clean_s42/dolly_quality/sft_u_clean_s42_dolly_test.jsonl`；SHA256 `b724877f40bd531dc632454c569145a34f5c16d7717c004bc58e1b390cf7dc01`
- 本地裁判：`/shared/public_models/Qwen3-32B`；协议 `local-fixed-reference-half-tie-preferences-v1`
- 只评已保存完整回答，不生成学生或参照回答，不调用外部 API。

| Soft Win Rate ↑（平局半分） | 95% CI | 有效/计划题目 | 单轮胜/平/负 | 双顺序一致率 | 本次复用/新增判断 |
|---:|---|---:|---|---:|---:|
| 27.40% | [24.45%, 30.45%] | 500/500 | 18.80% / 17.20% / 64.00% | 75.00% | 0/1000 |

每题匿名交换 A/B 顺序两次。每轮映射胜=1、平=0.5、负=0，先取同题两轮均值，再对完整题目算术平均。这不是 PostMark 将平局算全胜的 Soft Win Rate；本报告明确采用半分。
单轮胜/平/负只统计双顺序均成功题目的 2N 次判定。交换顺序导致的相反选择不伪装成真实平局，另报顺序一致率。解析失败、拒答、超长及截断输出不计平；缺少任一顺序的题目不进入主指标。
CI 按题目成对 bootstrap，不覆盖裁判偏差或训练种子变异。50% 是相对固定参照的偏好平衡，不是正确率。
覆盖率 100.00%；本次完整评测：True；缓存：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_up_dipper_s42_dolly_test.25d078830d2cb078/judgments.jsonl`；本次归档：`/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_up_dipper_s42_dolly_test.25d078830d2cb078/runs/20261222T013837Z_8da2b3a3.json`。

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
        1
      ],
      "gpu_uuids": [
        "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea"
      ],
      "tensor_parallel_size": 1,
      "gpu_memory_utilization": 0.98,
      "estimated_per_gpu_mib": 68632.79,
      "enforce_eager": true,
      "memory_accounting": "legacy_v1_total",
      "available_per_gpu_mib": 71805.6,
      "max_num_seqs": 2,
      "max_model_len": 8192,
      "communication_mode": "single_gpu",
      "communication_environment": {},
      "disable_custom_all_reduce": false,
      "communication_timeout_seconds": 180,
      "distributed_executor_backend": "mp",
      "cuda_visible_devices": "1",
      "cuda_device_order": "PCI_BUS_ID",
      "vllm_use_v1": "1",
      "max_num_batched_tokens": 4096,
      "enable_chunked_prefill": true,
      "worker_directory": "/shared/wwx/EasyGAD/diagnostics/results/utility_audit/soft_win_rate/cache/sft_u_up_dipper_s42_dolly_test.25d078830d2cb078/workers/20261222T090945_ae144389/plan_00",
      "gpu_inventory": [
        {
          "index": 1,
          "uuid": "GPU-aaaa1e22-8585-bcee-bf44-4dbbb57365ea",
          "name": "NVIDIA A100 80GB PCIe",
          "total_mib": 81920,
          "free_mib": 73444,
          "utilization": 0
        }
      ]
    }
  ],
  "input_generation": {
    "samples": 500,
    "empty_answers": 0,
    "mean_answer_characters": 1338.344,
    "student_model_paths": [
      "checkpoints/unified_sft/sft_u_up_dipper_s42/hf_model"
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
  "context_adjustment": null
}
```

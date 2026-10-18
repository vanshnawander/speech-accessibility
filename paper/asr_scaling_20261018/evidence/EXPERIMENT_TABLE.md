# Experiment evidence table

All figures are development results. Percent columns are percentages, not fractions. Subset and full Dev scores are separate experiments; this is a heterogeneous case study.

| ID | Parameters | Evaluation scope | WER % | CER % | Canonical evidence |
|---|---:|---|---:|---:|---|
| cohere_base_matched | 2065647872 | Full official Dev | 18.8566 | 12.8404 | `artifacts/cohere_lora/comparison.json` key `['baseline']` |
| cohere_lora_epoch1 | 2065647872 | Full official Dev | 8.8895 | 6.0132 | `artifacts/cohere_lora/comparison.json` key `['epochs', '1']` |
| cohere_lora_epoch2 | 2065647872 | Full official Dev | 8.4935 | 5.7263 | `artifacts/cohere_lora/comparison.json` key `['epochs', '2']` |
| cohere_lora_epoch3 | 2065647872 | Full official Dev | 8.4033 | 5.5940 | `artifacts/cohere_lora/comparison.json` key `['epochs', '3']` |
| cohere_lora_epoch4 | 2065647872 | Full official Dev | 8.4198 | 5.6033 | `artifacts/cohere_lora/comparison.json` key `['epochs', '4']` |
| cohere_lora_epoch5 | 2065647872 | Full official Dev | 8.5424 | 5.7058 | `artifacts/cohere_lora/comparison.json` key `['epochs', '5']` |
| cohere_merged_epoch3 | 2065647872 | Full official Dev | 8.4131 | 5.6031 | `artifacts/cohere_lora/comparison.json` key `['merged_metrics', '3']` |
| cohere_local_base | 2065647872 | Full official Dev | 18.5821 | 12.6495 | `artifacts/cohere_local_full_dev_batched/scores/cohere_base_bf16/all_47929/metrics.json` key `[]` |
| parakeet_lora_step4600 | 627008134 | Full official Dev | 15.0411 | 10.1198 | `artifacts/parakeet_full_dev_step004600/wer_cer.json` key `[]` |
| parakeet_full_followup | 627008134 | Full official Dev | 14.9645 | 10.0024 | `artifacts/parakeet_full_followup/wer_cer.json` key `[]` |
| parakeet_soap_20750 | 627008134 | Full official Dev | 13.1912 | 9.0392 | `artifacts/parakeet_refinement_local_step020750/results.json` key `['scores', 'all_47929']` |
| parakeet_soap_22000 | 627008134 | Full official Dev | 13.1171 | 8.9874 | `artifacts/parakeet_refinement_local_step022000/results.json` key `['scores', 'all_47929']` |
| moonshine_medium_5500 | 265898113 | Full official Dev | 18.1979 | 12.7104 | `artifacts/moonshine_streaming/full_dev/step_005500/wer_cer.json` key `[]` |
| moonshine_medium_6500 | 265898113 | Full official Dev | 17.8823 | 12.4883 | `artifacts/moonshine_streaming/full_dev/step_006500/wer_cer.json` key `[]` |
| moonshine_refinement_6000 | 265898113 | Fixed Dev500 quick normalized edit distance | 15.2897 | 10.6810 | `artifacts/moonshine_refinement/submissions/20261012_final/report.json` key `['selected', 0]` |
| moonshine_refinement_6500 | 265898113 | Fixed Dev500 quick normalized edit distance | 15.4670 | 10.8159 | `artifacts/moonshine_refinement/submissions/20261012_final/report.json` key `['selected', 1]` |
| moonshine_refinement_7000 | 265898113 | Fixed Dev500 quick normalized edit distance | 15.3972 | 10.6215 | `artifacts/moonshine_refinement/submissions/20261012_final/report.json` key `['selected', 2]` |
| moonshine_refinement_7500 | 265898113 | Fixed Dev500 quick normalized edit distance | 15.3963 | 10.4874 | `artifacts/moonshine_refinement/submissions/20261012_final/report.json` key `['selected', 3]` |
| moonshine_refinement_10500 | 265898113 | Fixed Dev500 quick normalized edit distance | 15.5405 | 10.6997 | `artifacts/moonshine_refinement/submissions/20261012_final/report.json` key `['selected', 4]` |
| moonshine_refinement_12500 | 265898113 | Fixed Dev500 quick normalized edit distance | 15.3596 | 10.4948 | `artifacts/moonshine_refinement/submissions/20261012_final/report.json` key `['selected', 5]` |
| tiny_gpu_epoch0 | 27092736 | Full official Dev | 39.5012 | 27.0259 | `artifacts/moonshine_tiny/cpu_qualification.json` key `['official_full_cpu_dev_metrics', 'config', 'provenance', 'full_dev_supervised_selection', 'full_dev', '0']` |
| tiny_gpu_epoch1 | 27092736 | Full official Dev | 22.1905 | 15.4462 | `artifacts/moonshine_tiny/cpu_qualification.json` key `['official_full_cpu_dev_metrics', 'config', 'provenance', 'full_dev_supervised_selection', 'full_dev', '1']` |
| tiny_gpu_epoch2 | 27092736 | Full official Dev | 21.0273 | 14.7134 | `artifacts/moonshine_tiny/cpu_qualification.json` key `['official_full_cpu_dev_metrics', 'config', 'provenance', 'full_dev_supervised_selection', 'full_dev', '2']` |
| tiny_gpu_epoch3 | 27092736 | Full official Dev | 20.2735 | 14.1695 | `artifacts/moonshine_tiny/cpu_qualification.json` key `['official_full_cpu_dev_metrics', 'config', 'provenance', 'full_dev_supervised_selection', 'full_dev', '3']` |
| tiny_gpu_epoch4 | 27092736 | Full official Dev | 20.0772 | 13.9881 | `artifacts/moonshine_tiny/cpu_qualification.json` key `['official_full_cpu_dev_metrics', 'config', 'provenance', 'full_dev_supervised_selection', 'full_dev', '4']` |
| tiny_gpu_epoch5 | 27092736 | Full official Dev | 20.0050 | 13.9535 | `artifacts/moonshine_tiny/cpu_qualification.json` key `['official_full_cpu_dev_metrics', 'config', 'provenance', 'full_dev_supervised_selection', 'full_dev', '5']` |
| tiny_cpu_final | 27092736 | Full official Dev | 20.1048 | 14.0539 | `artifacts/moonshine_tiny/cpu_qualification.json` key `['official_full_cpu_dev_metrics']` |
| compact_scratch_pilot | 2321351 | Dev100 diagnostic | 99.8539 | 91.4461 | `artifacts/compact_ctc/quick-quality.json` key `['scorer']` |
| indra_1m_original | 1062215 | Disjoint Dev1000 official SCTK | 72.0131 | 40.1698 | `artifacts/compact_ctc/cpu_finalize/small-evaluate.json` key `['accuracy']` |
| indra_1m_fitv3 | 1062215 | Disjoint Dev1000 official SCTK | 67.7406 | 36.4548 | `artifacts/compact_ctc/track2_variants/1m_package.json` key `['accuracy']` |
| native_2m | 2707201 | Dev500 quick normalized edit distance | 97.2529 | 92.3259 | `artifacts/compact_ctc/pretrained_ctc_2m_v1/train.json` key `['training.best_quick_wer', 'training.best_quick_cer']` |
| native_5m_early | 5873921 | Dev500 quick normalized edit distance | 99.3528 | 92.4749 | `artifacts/compact_ctc/pretrained_ctc_5m_v1/train.json` key `['training', 'initial_dev500']` |
| native_5m_step97500 | 5873921 | Disjoint Dev1000 official SCTK | 53.3127 | 34.7135 | `artifacts/compact_ctc/latest_packages/5m_step97500_verified/report.json` key `['accuracy']` |
| native_26m | 26457601 | Disjoint Dev1000 official SCTK | 27.3560 | 16.3090 | `artifacts/compact_ctc/recovered_status_20261018/experiments__compact_ctc_20261016_v1__pretrained_medium__cpu_optimized__report.json` key `['accuracy']` |
| qwen_base | 2038052480 | Dev200 quick normalized edit distance | 20.4935 | 14.3357 | `artifacts/model_candidates/qwen3_asr_1_7b/baseline_dev_200_metrics.json` key `[]` |
| qwen_step300 | 2038052480 | Dev200 quick normalized edit distance | 21.4726 | 15.1948 | `artifacts/model_candidates/qwen3_asr_1_7b/resume_step000300_dev_metrics.json` key `[]` |
| nemotron_baseline_dev | unverified | Dev200 quick normalized edit distance | 27.5672 | 21.1507 | `artifacts/streaming_parakeet/lora_result.json` key `['baseline_dev']` |
| nemotron_best_dev | unverified | Dev200 quick normalized edit distance | 27.3604 | 21.0832 | `artifacts/streaming_parakeet/lora_result.json` key `['best_dev']` |
| nemotron_cpu_base | unverified | Dev123 quick normalized edit distance | 25.1185 | 18.3900 | `artifacts/streaming_parakeet/official_123_cpu_streaming_accuracy_latency_summary.json` key `['scores', 'base']` |
| nemotron_cpu_adapter | unverified | Dev123 quick normalized edit distance | 25.0000 | 18.3710 | `artifacts/streaming_parakeet/official_123_cpu_streaming_accuracy_latency_summary.json` key `['scores', 'adapter']` |
| glm_nano_zero_shot | unverified | Full official Dev | 23.8907 | 17.6183 | `paper/asr_scaling_20261018/evidence/glm_full_dev.json` key `[]` |
| native_2m_cpu | 2707201 | Disjoint Dev1000 official SCTK | 97.4229 | 92.5550 | `paper/asr_scaling_20261018/evidence/ctc_2m_cpu_report.json` key `['accuracy']` |
| native_5m_earlier_cpu | 5873921 | Disjoint Dev1000 official SCTK | 55.8048 | 37.5180 | `paper/asr_scaling_20261018/evidence/ctc_5m_early_cpu_report.json` key `['accuracy']` |

## Official Dev123 latency

| Model | TTFT P50 / P95 ms | Stable TTFT P50 / P95 ms | TTLT P50 / P95 ms |
|---|---:|---:|---:|
| 1mfitv3 | 383.34 / 740.27 | 615.24 / 1217.16 | 58.05 / 98.60 |
| 5m97500 | 594.98 / 1196.63 | 697.96 / 1917.15 | 59.43 / 98.90 |
| tinyepoch5 | 613.54 / 1578.58 | 1720.08 / 5310.45 | 170.65 / 368.12 |

## Controlled Tiny sequence-distillation pilot

Official SCTK on fixed Dev1000; 4,096 Train-only pseudo-label recordings; 56 student updates over two epochs. Neither candidate passes the improvement gate, and no full-Dev distilled score is claimed.

| Candidate | WER % | CER % |
|---|---:|---:|
| tiny_distillation_parent | 19.4340 | 13.0339 |
| tiny_distillation_epoch1 | 19.6173 | 13.2154 |
| tiny_distillation_epoch2 | 19.4668 | 13.1164 |

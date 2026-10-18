# ASR experiment and claim audit

This read-only reconstruction uses repository artifacts and three small result reports fetched from the existing Modal volume on 18 October 2026. No model training was launched. `experiment_ledger.json` and `experiment_table.csv` provide exact source paths, JSON key paths, numerical values and source hashes; `model_results.tex` supplies a main-paper table. Existing guides mix completed results, proposals and stale progress; the checkpoint-specific JSON reports are canonical.

During paper preparation the user requested stopping Modal training until local downloads finish. The remaining 5M training run was stopped by the parent agent at committed step 106,000, epoch 59. The CPU result in this paper remains the previously frozen and qualified **step 97,500, epoch 54** package. Its metrics cannot be attributed to the later stopped checkpoint.

## Interpretation and evaluation scope

The experiments support a retrospective case study of adaptation, extreme compression and CPU streaming engineering for atypical English speech. They do **not** establish a parameter-only scaling law: architecture, tokenizer, pretrained source, eligible data, duration filters, optimizer, updates, precision and evaluation population vary. A size–accuracy plot must label protocol differences and avoid fitting a causal scaling curve.

All audited figures are **development results**. No hosted Codabench test result, leaderboard rank or untouched test-set score was identified. Repeated checkpoint and backend selection on Dev introduces selection bias. The compact models' 500-record selection set is disjoint from their 1,000-record final measurement set, but both remain subsets of official Dev. Principal runs use one seed; no full-Dev confidence intervals or systematic speaker-group analysis were identified.

Official scoring normalizes both references and uses SCTK with clipped minimum-of-two-reference WER and CER at the recording level. These values must not be presented as conventional pooled single-reference corpus WER. Quick edit-distance diagnostics and official SCTK scores are labeled separately in the ledger.

## Architecture and verified parameter counts

| Family | Parameters | Executed configuration and important distinction |
|---|---:|---|
| Original scratch causal Conformer configurations | 2,321,351 / 5,177,671 | Six blocks, widths 128 / 192, FFN expansion 4, attention over 64 past frames, convolution kernel 15, 20 ms output interval. The width-128 teacher arm produced a failed early Dev100 result; the four-arm convergence comparison did not finish. These are not the later native 2M / 5M models. |
| Indra inspired causal character CTC | **1,062,215** | Ten residual causal depthwise convolution blocks; width 128, expansion 256, squeeze 64, kernel 9, dilations [1,2,4,1,2,4,1,2,4,1]. Per-frame LayerNorm; causal prefix sum/count squeeze-excitation with FP32 accumulators; stride-2 stem, 20 ms outputs, 39 classes. **This is not a Conformer.** |
| Native single-block FastConformer CTC | **2,707,201** | Keep encoder block 15 from the adapted 16-block source; retain causal subsampler, BPE head and cache semantics; 80 ms output grid, attention context [70,0]. |
| Native three-block FastConformer CTC | **5,873,921** | Keep blocks [0,7,15] from the same source; original 1,024-piece SentencePiece plus blank; 80 ms output grid and context [70,0]. |
| Adapted FastConformer CTC | **26,457,601** | Remove the RNNT head from NVIDIA's medium streaming hybrid model; preserve encoder and CTC weights. Original serialized attention context is [70,13], despite the model name containing “80ms.” Adapt contexts [70,0] and [70,1]; the selected CPU backend uses [70,1]. |
| Moonshine Tiny | **27,092,736** | Audio encoder and autoregressive decoder; all weights fine-tuned. CPU package uses FP32 ONNX with decoder KV caching, growing 20-second audio windows and inference every two seconds. Its audio encoder is not incremental. |
| Moonshine Streaming Medium | **265,898,113** | Pretrained 50 Hz frontend, sliding-window encoder, adapter and autoregressive decoder; full-weight adaptation. The HF CPU submission wrapper re-decodes bounded growing windows; a verified native incremental ONNX audio runtime was not used. |
| Parakeet Ultra | **627,008,134** | Initial q/v LoRA rank 8, alpha 16 trains 786,432 parameters; later full-weight AdamW follow-up and SOAP refinement. Final refinement uses FP32 master weights with BF16 autocast. Distinct from Nemotron streaming. |
| Nemotron streaming | exact count not audited; public name 0.6B | Cache-aware FastConformer/RNNT at a 560 ms operating point; q/v LoRA rank 16 for 300 updates. |
| Qwen3-ASR-1.7B | **2,038,052,480** | Count includes audio components. Actual full-weight smoke and resumed training were executed; the marketed size does not equal whole-model count. |
| Cohere Transcribe | **2,065,647,872** | Conformer encoder plus autoregressive Transformer decoder. Rank-32 LoRA adds 65,798,144 trainable parameters; unmerged total 2,131,446,016. Merged inference returns to base tensor shapes. |
| GLM-ASR-Nano-2512 | exact count not audited | Completed zero-shot BF16 greedy full-Dev evaluation. Do not invent a count from its name. |

Count evidence: `artifacts/compact_ctc/track2_variants/1m_package.json:model.parameters`; `pretrained_ctc_{2m,5m}_v1/preflight.json:parameters`; `pretrained_medium/convert.json:pure_ctc_parameters`; `artifacts/moonshine_tiny/status_current.json:["workflow.json"].model_parameters`; `artifacts/moonshine_refinement/launch_v2_console.log` ready events; `artifacts/parakeet_refinement/resume_verification_20261013.json:parameters`; Qwen `smoke_result.json:trainable_parameters`; `artifacts/cohere_transcribe/status.json:["workflow.json"].smoke.total_parameters`; Cohere `benchmark.json:results[*].{total_parameters,trainable_parameters}`.

## Data populations

- Official Train contains **336,075 recordings, 875 speakers and 742.715902 hours**, with maximum duration 180.21 seconds. Cohere all-Train LoRA and Moonshine Tiny use all these recordings. Cohere's audit excludes zero recordings and verifies zero Train/Dev speaker overlap. Source: `artifacts/cohere_lora/audit.json`.
- Official Dev contains **47,929 recordings, 124 speakers and 106.616675 hours**. Source: full-Dev result JSONs and the local Parakeet full-Dev reports.
- Early Moonshine Streaming Medium uses **284,695** Train recordings shorter than 12 seconds from 855 speakers, with 200 held-out Train recordings from 20 other speakers. Initial Parakeet LoRA uses 284,692 after tokenizer filtering. Sources: `moonshine_streaming/data_audit.json` and `parakeet_best_snapshot/run_config.json`.
- Broader Moonshine / Parakeet refinement uses **325,307** eligible recordings, with 0.5–60 second duration and tokenizer limits, excluding held-out Train speakers. Source: `moonshine_refinement/audit.json` and Parakeet ready/config evidence.
- The scratch CTC 40 ms audit accepted 327,981 recordings / 721.588942 hours. Its 20 ms revision accepted 328,005 / 721.6114 hours. These historical counts are not the final compact-model corpus.
- The final shared CTC corpus contains **279,349 recordings, 855 speakers and 560.652914 hours**. The pretrained BPE vocabulary excludes 48,656 unknown-symbol targets relative to the larger character-eligible corpus. The student Train holdout contains 185 usable recordings from 20 speakers. Source: `pretrained_medium/preflight.json:data.splits`.
- The shared float16 feature cache occupies **32,286,104,320 bytes** in 273 shards; it does not add audio hours. Source: `pretrained_medium/features.json`.
- Cohere decoded 259,522 of 279,349 recordings within its original time limit; **248,881** auxiliary transcripts passed the gate. Exclusions: 19,827 not decoded, 1,996 unknown/unalignable, 8,640 excessive disagreement, five capped. Gate: normalized CER ≤ 0.3, nonempty, uncapped, known BPE and CTC feasible. Human labels remain on every recording. Source: `pretrained_medium/prepare-targets.json`.
- The Cohere teacher saw the 20 speakers held out from student training because it was fitted to all official Train speakers. Student holdout loss therefore is not independent of teacher adaptation. Official Dev speakers remain excluded from all training and pseudo-label generation.

## Training recipes and completed outcomes

### Cohere

Rank 32 / alpha 64 / dropout 0.05 LoRA covers encoder and decoder attention and FFN projections. Frozen base weights are BF16; adapter parameters and optimizer moments FP32; compute BF16; BatchNorm statistics frozen. Fused AdamW uses betas (0.9,0.999), weight decay 0.01, peak LR 1e-4, 552 warmup updates, cosine decay and clipping at one. The policy allows 64 records, 256 padded seconds, attention cost 40,000 and 8,192 padded decoder tokens, with four accumulated microbatches and two-update prefetch. Loss weights valid target tokens. All five epochs completed, totaling 18,411 updates.

Full-Dev epoch selection chose epoch 3: **8.403328% WER / 5.594030% CER unmerged**. The actual merged teacher was re-evaluated at **8.413081% / 5.603123%**; use this deployed result. The matched production baseline is **18.856648% / 12.840393%**, while an earlier local baseline used different execution and scored 18.5821% / 12.6495%. Exact optimizer / RNG replay was checked in the smoke test. Canonical sources: `cohere_lora/training_config.json`, `comparison.json`, `smoke.json`.

### Moonshine Tiny

All weights and optimizer states are FP32 with BF16 computation. Valid-length CE includes EOS and excludes padding. AdamW uses betas (0.9,0.98), weight decay 0.01, LR 5e-5, 326 warmup steps and clipping at one; policy 256 items / 1,536 padded seconds / attention cost 60,000 / 32,768 decoder tokens, accumulation two. Five epochs complete 6,535 updates. GPU full Dev improves from **39.501151% / 27.025950%** to **20.0050% / 13.95354%**. Exact CPU package: **20.10475% / 14.05392%**.

A frozen Cohere pilot used 4,096 Train-only recordings and accepted 3,866 transcripts. The deployed provenance explicitly says `distillation_full_dev_improvement_verified:false`; the package retains supervised epoch 5. Teacher acceptance does not establish student improvement.

### Moonshine Streaming Medium

The initial under-12-second corpus completed one pass at step 4,449, with FP32 states / BF16 compute, fused AdamW, LR 2e-5, 500-step warmup and batches up to 96. Continuation restored optimizer state, warmed from 2e-6 to 8e-6 for 200 updates and decayed to 8e-7. Four 500-step Dev checks without a 0.1 percentage-point WER improvement stopped at 7,500. Quick Dev200 selected 5,500 by WER and 6,500 by CER; subsequent full Dev found **6,500 better on both: 17.88225% / 12.48825%**.

A separate broad-corpus refinement began from that checkpoint, compared 40-step AdamW / SOAP pilots and selected AdamW for its lower Train-probe NLL. It packaged six Dev500 candidates at steps 6k, 6.5k, 7k, 7.5k, 10.5k and 12.5k. These are **separate run-local step numbers**; they must not be confused with the earlier full-Dev step 6,500. Their one-record package smoke tests scoring zero WER are functional checks, not accuracy benchmarks. No full-Dev result for this later refinement is established by these artifacts.

### Parakeet and Nemotron

Initial Parakeet LoRA step 4,600 scores full Dev **15.04113% / 10.11978%**. The 300-update full-weight follow-up, selected at step 250, scores **14.96452% / 10.00244%**. Broad SOAP refinement trains all 627M parameters. In the 40-update optimizer pilot SOAP was within 0.1% of AdamW's final Train loss and met heldout / CER guardrails; this does not prove universal optimizer superiority. A controlled precision migration restored moments, RNG and cursor; gradient relative error was about 4.67e-6 at the audited resume.

Local full-Dev evaluation of refinement step **22,000 scores 13.117069% / 8.987357%**, with 350 empty outputs retained. Step 20,750 scores 13.191201% / 9.039243%, with 353 empties. Earlier Dev500 selection labels favored 20,750, while the later full-Dev comparison favors 22,000. Training stopped at the user's request; do not claim eight completed epochs.

Separate Nemotron streaming q/v LoRA completes 300 updates with only a small quick Dev200 gain: WER 27.5672% → 27.3604%. Its quick CPU Dev123 scores are approximately 25% WER, and old latency probes lack current stable-TTFT qualification.

### Compact CTC models

The 26M model keeps the original pretrained encoder and CTC head, adapting mixed contexts [70,0] / [70,1] with human CTC plus 0.2 filtered Cohere sequence CTC. It completes the planned baseline adaptation before compression. Its selected CPU dynamic INT8 model, context [70,1], scores **27.355978% WER / 16.309036% CER on disjoint Dev1000**. This is not a full-Dev score.

Final 1M fitting uses human CTC plus 0.2 Cohere sequence CTC. The fitting recipe explicitly disables acoustic feature KD, SpecAugment and dropout. The attempted teacher-grid alignment failed because actual output lengths differed from assumed ceil(T/8); no guessed alignment or feature projector was retained. The initial fitting LR is 3e-4 with controlled later resume schedules. Fit v3 ends at update **185,662 / branch epoch 90**, selecting step **109,000** by Dev500. CPU Dev1000 is **67.74056% / 36.45479%**. These results remain poor; extensive training did not establish useful generalization. Branch counters are not proof of 90 uniform epochs from original random initialization.

The native 2M / 5M students prune the adapted teacher while preserving its vocabulary and acoustic time grid. Their objective is human CTC + 0.2 Cohere CTC + 0.1 native frame KL. Temperature is two; blank-dominated teacher frames receive weight max(1 − p(blank), 0.05). Only the native CTC teacher supplies aligned distributions; Cohere is autoregressive and supplies transcript sequences. Teacher weights are frozen, and Dev never enters training. Production uses BF16 compute / FP32 states, fused AdamW, clipping at one and up to 192 items / 1,536 padded seconds. Native SpecAugment and dropout 0.1 remain active.

The 2M model was stopped by the user because it failed to improve meaningfully. Selected step 12,000 CPU Dev1000 scores **97.422904% / 92.554957%** and **fails** the official contract: 116 / 123 first stable words occur before MFA onset (94.31%), although final batch/stream transcripts agree for all 123. This is a negative result, not a latency improvement.

The 5M step **97,500 / epoch 54** frozen package scores **53.312707% / 34.713483%** on CPU Dev1000, improving on an earlier frozen selection at **55.804765% / 37.517989%**. It remains well above the requested accuracy target. The later stopped recovery is a separate artifact with no qualified accuracy or latency result in this audit.

### Qwen and GLM

Qwen's four-update smoke verified checkpoint reload, and actual resumed full-weight training reached at least step 300. Fixed quick Dev200 WER changes from **20.49349%** pretrained to **21.47260%** at step 300, with CER 14.33566% → 15.19482%. The user stopped this run. No full-Dev trained result or successful completed convergence is established.

GLM zero-shot full Dev is canonically **23.890693% WER / 17.618294% CER**, 47,929 utterances. The raw report is now `evidence/glm_full_dev.json`, fetched without launching compute. Complete recordings are processed as single requests; 3,520 predictions use L40S / batch eight, then 44,409 use A10 / batch 64 with recorded resumable transitions. It is a zero-shot comparator, not a fine-tuned model.

## Train128 memorization diagnostic

The 5M step-59k checkpoint and optimizer were cloned for an isolated experiment. All arms start at 34.1623% WER / 22.4604% CER on 128 Train recordings; 32 other Train recordings are controls, with no Dev or Test training. Production weights were unchanged.

| Arm | Updates | Train128 WER / CER | Unseen Train32 WER |
|---|---:|---:|---:|
| Original augmentation and joint objective | 400 | 4.97382% / 2.47575% | 41.6667% |
| No augmentation / dropout, joint objective | 100 | 1.43979% / 0.68913% | 38.2353% |
| No augmentation / dropout, human CTC only | 100 | 1.43979% / 0.38285% | 42.1569% |

This demonstrates optimization and capacity to memorize 128 recordings. It does not establish full-corpus overfitting, sub-20% Dev error or generalization benefit from removing regularization. At the matched 100-step point the original arm's control WER is 37.2549%, slightly better than the clean joint arm. Source: `artifacts/compact_ctc/fit_diagnostic/report.json:arms`.

## Latency and qualification

Official code is pinned to commit `43a5e5f074ae7793cc8cd96016048711ec94d9dc`; the competition image is pinned to amd64 digest `bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406`. Audio is 16 kHz mono, delivered in 100 ms chunks. Accuracy and latency passes use the same algorithm. Normalized final transcripts must match; more than 5% early stable first words causes rejection.

TTFT measures first nonempty text minus sender start plus MFA speech onset. Stable TTFT uses the first event after which the first normalized word matches the final hypothesis and remains stable. TTLT measures final-visible time minus actual oracle audio end. Model loading precedes stream timing. Ranking uses the average of P50 stable TTFT and P50 TTLT, not ordinary TTFT.

| Model | TTFT P50 | Stable TTFT P50 / P95 | TTLT P50 | Scope |
|---|---:|---:|---:|---|
| 1M fit v3 | 383.34 ms | 615.24 / 1,217.16 ms | 58.05 ms | Official code, CPU Dev123; do not assert identical Docker without a digest artifact |
| 5M step 97,500 | 594.98 ms | 697.96 / 1,917.15 ms | 59.43 ms | Exact ZIP, pinned Docker, CPU Dev123 |
| Moonshine Tiny epoch 5 | 613.54 ms | 1,720.08 / 5,310.45 ms | 170.65 ms | Exact ZIP, pinned Docker, CPU Dev123 |

All three have 123 / 123 normalized final matches and zero early emissions in these reports. Only the failed 2M candidate has conspicuously early emissions. Medium Moonshine and Nemotron historical probes are not measurements of the current exact stable-TTFT protocol.

The 5M package already spends only **2.36 ms median / 4.59 ms P95 computing a chunk** (RTF 0.0312), while stable TTFT is 698 ms. This rules out raw model compute as the main observed wall-time component; it does not itself causally decompose acoustic evidence, CTC emission delay, frontend availability and chunk cadence. First-word stability requires enough evidence and should also be checked against first-word correctness. Quantization alone cannot plausibly remove hundreds of milliseconds of acoustic waiting. Sub-100 ms stable TTFT is unachieved and cannot be guaranteed under 100 ms delivery and an 80 ms acoustic grid.

For step 97,500, dynamic INT8 passes the accuracy tolerance but the final speed remeasurement is 4.447 ms versus FP32 4.429 ms P95, selecting FP32. A faster isolated thread-search number for INT8 is not the final backend-selection measurement. The 62.5 MB ZIP contains two ONNX graphs with repeated weights, so package bytes are not a direct inference parameter count.

Tiny's old custom probe reported approximately 619 ms TTFT and 122 ms TTLT. Those are superseded by the current official audit above, which adds stable TTFT and measures different EOF timing. The full CPU qualification taking **11,287.196 seconds**, under the 15,000-second budget, used the old paced probe; the newer official latency audit was run separately. Do not claim an uninterrupted new-official two-pass deadline test without explaining that distinction. Full Dev CPU accuracy is verified for Tiny; full Dev accuracy for Medium is GPU decoded, and compact CTC accuracy remains a 1,000-record subset.

## Efficiency, recovery and remaining evidence gaps

The 32.286 GB feature cache removes repeated WAV and FFT work. Actual GPU utilization is not 100%: a saved audit window observes 49.61% for 1M, 70.12% for 2M and 74.03% for 5M, with inferred checkpoint pauses of 5.78, 8.97 and 9.93 seconds respectively. These are windowed observations, not whole-experiment averages. Cohere's selected-policy benchmark reaches 85.75–98.5%, but startup, evaluation and checkpoint gaps reduce end-to-end utilization. Allocated GPU-hours are not equivalent to fully occupied compute, and no billing statement was audited.

Immutable recovery generations retain model, optimizer, RNG, exact sample cursor and source/config identity, with latest pointers. Private HF backups preserve checkpoint versions and checksum verification; package CRC / member-hash checks preserve deployment identity. These are engineering and reproducibility results, not accuracy evidence. The 115.04 GB local export includes audio, features, teachers, configs and recovery assets; it is not 115 GB of audio and does not contain every historical intermediate checkpoint.

Needed before stronger scientific claims: an untouched test set; matched-data, matched-budget size comparisons; sequence / frame distillation ablations; tokenizer and frame-rate ablations; validated emission-latency objectives; speaker-level uncertainty and error analysis; first-word correctness; and full CPU Dev accuracy for compressed models. None should be described as already completed.

## Additional canonical completion checks

The fetched `ctc_26m_final_progress.json` confirms step 14,256, epoch index 7, `training_complete:true`; the original local `artifacts/compact_ctc/pretrained_medium/training/progress.json` is stale at step 11,900. The fetched `ctc_26m_final_export.json` confirms the selected b06c... model used for native compression.

The fetched `tiny_distillation_decision.json` supplies the controlled negative distillation comparison: supervised parent Dev1000 WER / CER **19.43399% / 13.03391%**; distilled epoch 1 **19.61727% / 13.21544%**; distilled epoch 2 **19.46679% / 13.11639%**. Two pilot epochs comprise 56 L4 updates. The improvement gate is false, so no full-Dev distilled evaluation was justified. The deployed student remains supervised epoch 5.

# Streaming ASR training and CPU evaluation

## Competition contract

[Track 2 starting-kit instructions](../../SAPC-template/track2_starting_kit/README.md) require a root-level `model.py` with `Model.__init__`, `set_partial_callback`, `reset`, `accept_chunk`, and `input_finished`. Inference runs on CPUs only. Audio arrives in 100 ms, 16 kHz mono float32 chunks. The batch accuracy pass sends chunks without pacing; the latency pass sends them in real time. The submission time limit is 15,000 seconds. A model probe alone does not satisfy this interface.

## Completed Nemotron streaming experiment

The candidate is [NVIDIA Nemotron ASR Streaming English 0.6B](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b), a cache-aware FastConformer/RNN-T. The 560 ms operating point was used. `scripts/training/streaming_parakeet_lora_worker.py` trained query/value LoRA rank 16, alpha 32 for 300 batch-1 updates with AdamW and cosine learning rate. It used 200 held-out Train recordings for loss and 200 fixed Dev recordings for offline WER/CER. The model and adapter hashes are in `artifacts/streaming_parakeet/stage_report.json` and `trained_models/streaming_parakeet/nemotron_lora_r16_step0300/adapter/`.

| Measurement | Base | LoRA |
|---|---:|---:|
| Held-out Train loss | 1.2764 | 1.2216 |
| Offline Dev 200 WER, quick two-reference score | 27.567% | 27.360% |
| Offline Dev 200 CER, quick two-reference score | 21.151% | 21.083% |
| Genuine CPU streaming Dev 123 WER, quick two-reference score | 25.118% | 25.000% |
| Genuine CPU streaming Dev 123 CER, quick two-reference score | 18.390% | 18.371% |
| Genuine CPU streaming Dev 123 empty outputs | 9 | 10 |
| Genuine CPU streaming Dev 123 median TTFT from MFA speech start | 2.125 s | 1.998 s |
| Genuine CPU streaming Dev 123 median TTLT after oracle audio end | 0.414 s | 0.235 s |

The streaming run used the model's cache-aware Transformers feature generator, with model chunks exposed according to 100 ms audio availability. The 123-file results cover every row of the official `Dev_streaming.csv`, not the 47,929-file full Dev set. The WER/CER values above use the same local dual-reference normalization as the training probe, not official SCTK. The 123-file latency measurements ran on a Modal 8-vCPU CPU; per-file partials and timings are in `artifacts/streaming_parakeet/official_123_cpu_{base,adapter}_streaming_probe.json`, with combined scores in `official_123_cpu_streaming_accuracy_latency_summary.json`.

On the local Intel Core i7-13620H with eight PyTorch threads, the adapted model produced 11 empty outputs and **25.059% WER / 18.484% CER** on the same 123 files. Its median **TTFT was 1.922 s from MFA speech start** and median **TTLT was 0.208 s after oracle audio end**. The full local report and every partial are in `artifacts/streaming_parakeet/local_123_cpu8_adapter_paced.json`. These are device-specific measurements, not leaderboard scores.

An unpaced 20-file local CPU throughput probe found mean compute time per file of 3.051 s with 1 PyTorch thread, 2.155 s with 2, 1.484–1.552 s in separate 4-thread runs, 1.787 s with 6, and 1.766 s with 8. Four threads was fastest in this small sample. These timings measure throughput only; they are not TTFT or TTLT and do not establish full Dev completion time. The results, including both 4-thread trials, are in `artifacts/streaming_parakeet/local_cpu_thread_benchmark.json`.

The CPU probe still needs a five-method Track 2 wrapper, complete Dev accuracy pass, and a timed ingestion run before submission. A 50-file unpaced Modal CPU8 probe averaged 2.028 compute seconds per file, with three empty outputs; its 47,929-file single-worker projection is about 97,192 seconds. That projection is not a measured full-run duration and does not account for multiple worker processes.

## Moonshine Streaming Medium training and continuation

The [Moonshine Streaming Medium model card](../../moonshine-streaming-med/README.md) describes a 50 Hz frontend, bounded sliding-window encoder, adapter, and autoregressive decoder. The downloaded 1.06 GB checkpoint was staged on Modal and SHA-256-matched to the local copy (`artifacts/moonshine_streaming/stage_report.json`). The 266M-parameter model is being **fully fine-tuned**, preserving its streaming architecture. Training runs on an L40S; CPU-only inference and native streaming export are separate validation steps.

The audited remote split has 284,695 Train recordings from 855 speakers and 200 held-out Train recordings from 20 other speakers. Train, held-out, and Dev have zero speaker and recording-ID overlap (`artifacts/moonshine_streaming/data_audit.json`). Baseline on the fixed 200-file Dev sample was **45.117% WER / 38.184% CER with 60 empty outputs** using a quick dual-reference score. The first epoch completed at step 4,449 under Modal experiment path `experiments/moonshine_streaming_medium_full_b96_prefetch_v3/main` (app `ap-zIywuvblDgG4Z9Eifv2vmb`); it reached the end of the planned data pass, not the early-stopping condition.

The first-epoch recipe was FP32 model and optimizer state, BF16 autocast, fused AdamW, peak learning rate 2e-5, 500-update warmup, cosine decay to 10% of peak, weight decay 0.01, gradient clip 1, batch size up to 96 with a padded-audio and attention-cost cap, and concurrent WAV prefetch. It covered all eligible Train recordings once. Held-out loss was checked every 500 updates; Dev WER/CER every 1,000 and at the final step. `scripts/training/modal_moonshine_streaming_train.py` and `scripts/training/moonshine_streaming_train_worker.py` are the first-epoch training code.

| Step | Held-out Train loss | Dev 200 WER | Dev 200 CER |
| ---: | ---: | ---: | ---: |
| 0 | 0.9344 | 45.117% | 38.184% |
| 1,000 | 0.2916 | 22.693% | 15.859% |
| 2,000 | 0.2259 | 22.165% | 15.778% |
| 3,000 | 0.2000 | 21.158% | 14.814% |
| 4,000 | 0.1942 | **19.754%** | **13.764%** |
| 4,449 | **0.1891** | 20.082% | 14.160% |

The continuation loads the exact step-4,449 model **and optimizer state** and starts a newly shuffled epoch. It keeps the original step-4,000 checkpoint as a candidate because that had the lowest measured Dev WER. The resumed optimizer warms from 2e-6 to 8e-6 over 200 updates, then cosine-decays to 8e-7. Every 500 updates it scores held-out Train loss and all 200 fixed Dev records, retains up to five lowest-WER checkpoints, and stops after four checks without at least a 0.1-percentage-point WER improvement. Eight additional epochs are a safety ceiling; if reached while still improving, another continuation is needed. The continuation path is `experiments/moonshine_streaming_medium_full_b96_prefetch_v3/continued_from_step_004449/main` (app `ap-jJVbFpfk8LV6sggTgWfvo9`); code is `scripts/training/modal_moonshine_streaming_continue.py` and `scripts/training/moonshine_streaming_continue_worker.py`. A one-step L40S smoke test restored step 4,449 and completed step 4,450 before the continuation was launched.

The first continuation check at step **4,500** improved the fixed Dev sample to **19.220% WER / 13.191% CER**, with held-out loss **0.1901**. Step **5,000** worsened to **20.641% WER / 14.376% CER**, with held-out loss **0.1939**. The step-4,500 model remains the best by Dev WER; one of the four allowed nonimproving checks has elapsed. The model is still training.

Batch-96 smoke tests used **29.2 GB peak allocated GPU memory** on the L40S. Concurrent prefetch reduced the measured data wait on one larger smoke batch from 0.89 s to 0.12 s. The full run uses an attention-cost cap for long recordings because activation memory can rise faster than audio duration alone.

Fused AdamW was chosen as the initial optimizer because this is continued training of a pretrained encoder-decoder model. [Lion's original paper](https://arxiv.org/abs/2302.06675) reports different learning-rate and batch-size behavior, so a direct swap would need its own tuned comparison. [PyTorch's Muon documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) targets hidden matrix parameters and pairs Muon with AdamW for other tensors; [a fine-tuning study](https://arxiv.org/abs/2605.10468) reports that naively switching Adam-pretrained models to Muon can degrade results. Neither establishes better SAPC2 Moonshine WER. A controlled optimizer pilot can be considered if the first held-out/Dev checks stall.

The checkpoint is not yet a CPU Track 2 artifact. The model card says the Transformers path is not fully efficient streaming; the [native Moonshine runtime](https://github.com/moonshine-ai/moonshine) uses ONNX Runtime `.ort` files. After training, export and quantize the selected weights, verify the exported predictions, implement the five-method interface, and run both CPU passes before submission.

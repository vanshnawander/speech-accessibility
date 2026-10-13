# Parakeet progress and submission snapshot, October 12, 2026

Production training continues in `ap-bWxaT0BwirUCg6WhQNLa2Y` on an L40S.
The durable status check recorded update 7541, epoch 2, at approximately 21:00 IST.
The run uses full FP32 training, SOAP for eligible matrices and AdamW for the
remaining parameters. BF16 training previously produced unstable gradients.

## Learning progress

These metrics use the fixed 500-record Dev sample and quick dual-reference scoring.
They are not official full-Dev results.

| Update | Train-probe NLL | Held-out NLL | Dev WER (%) | Dev CER (%) |
| --- | ---: | ---: | ---: | ---: |
| 7000 | 0.461520 | 0.390509 | 14.7251 | 9.8912 |
| 7250 | 0.458719 | 0.387952 | 14.8649 | 10.0208 |
| 7500 | 0.456784 | 0.384504 | 14.9680 | 10.0697 |
| 7750 | 0.452837 | 0.382977 | 14.4921 | 9.7755 |

NLL continues improving. Dev transcription metrics worsened at 7250 and 7500,
then improved to a new best at 7750. A refreshed status recorded update 7784,
with 67.92 hours remaining for the eight-epoch budget. Step 7750 is the best
retained checkpoint on both WER and CER. It is packaged once on CPU, with both
upload names referring to that same archive after download verification.
Earlier WER step 6281 (14.6384% WER, 9.9378% CER) and CER step 6750 (14.7018%
WER, 9.8496% CER) remain saved as immutable historical snapshots.

## Measured performance

A 15-second `nvidia-smi` sample on the existing production container recorded
71.87% mean GPU utilization, with eight samples at 100%. Occupied GPU memory
was 36,275 MiB (35.42 GiB), of 46,068 MiB visible. The latest training event
reported 26.28 GB peak allocated and 37.42 GB reserved in PyTorch.
The raw observations are saved in
`artifacts/parakeet_refinement/gpu_utilization_measured_20261012.json`.

Maximum microbatch size is 32, with four microbatches per update. Length and
joint-memory limits reduce individual microbatches when recordings are long.
The sampled update contained 65 recordings, 416.18 seconds of audio, 72.12%
padding efficiency, and took 4.62 seconds. Average elapsed time since resuming
was 5.76 seconds per update, including observed evaluation and saving overhead.
The reported remaining ETA was 68.34 hours for the full eight-epoch budget.
This estimate changes with recording lengths and future evaluation overhead.

FP32 matmuls, exact TDT alignment implemented as many small GPU operations,
encoder/joint recomputation, and serial Dev decoding are candidates for profiling.
No throughput gain has been established for a replacement implementation.
TF32 benchmarking was deferred when the user directed focus to downloading and
packaging on CPU. No precision or batching change was applied to production,
and production was not restarted.

## Submission packaging

The initial WER snapshot passed two real-WAV Model/native GPU parity checks.
Its L4 packaging app was stopped after the archive export completed. The CER
L4 app was also stopped after the user requested CPU-only packaging.
The publisher now allocates CPU only and verifies full FP32 tensor metadata,
archive layout, CRCs, and archive/member checksums before downloading.

Expected local upload files are:

- `artifacts/submission_ready/track1/parakeet_best_wer_submission.zip`
- `artifacts/submission_ready/track1/parakeet_best_cer_submission.zip`

`scripts/submission/finalize_parakeet_submissions.py` publishes those names only
after both local archives pass verification. The resulting README and
`parakeet_verification.json` contain the exact selected steps and checksums.
Both archives include `model.py`, `setup.sh`, and complete `base_model/` weights,
tokenizer, and configuration files. Their inference retains FP32 master weights
with BF16 autocast, matching the training Dev decoding policy.

Finalization completed: both ready upload names select the same verified
step-7750 archive. Older step-6281 and step-6750 ZIPs remain saved. CPU-only
packaging/download jobs completed; no packaging GPU remains running.

# Selected Moonshine checkpoints and evaluation

The evaluations described here are complete. On all 47,929 official Dev records,
step 5500 scored **18.20% WER / 12.71% CER**, and step 6500 scored
**17.88% WER / 12.49% CER** with official SCTK scoring. Both packaged models also
completed the 123-record paced CPU streaming probe. See
[the completed submission results](../../artifacts/moonshine_streaming/SUBMISSION_RESULTS.md)
for ZIP paths, latency numbers, checkpoint hashes, and validation scope.

The full-weight Moonshine continuation **early stopped at step 7,500** after four 500-step checks without a 0.1-percentage-point WER improvement. On the fixed 200-record Dev probe, step **5,500** had the lowest WER (**18.793% WER / 13.270% CER**) and step **6,500** had the lowest CER (**19.097% WER / 12.917% CER**). Both original checkpoints remain in the Modal training volume. These are quick two-reference sample scores, not full Dev or official SCTK results.

`scripts/evaluation/modal_moonshine_full_dev.py` evaluates both selected checkpoints on all **47,929** official Dev recordings using L40S GPUs. It decodes every audio sample, dividing clips over 20 seconds into consecutive 20-second segments. It builds the segment plan from manifest durations and checks WAV headers as each batch is read, so the GPU does not sit idle for a serial full-dataset header scan. The final segment reads the WAV's actual EOF. It persists every segment result, so interrupted runs resume without losing committed predictions. Run a 32-record smoke test first:

```bash
conda run --no-capture-output -n fi-bench modal run scripts/evaluation/modal_moonshine_full_dev.py --smoke
```

Then launch one detached app per checkpoint, allowing the two L40S evaluations to proceed in parallel:

```bash
conda run --no-capture-output -n fi-bench modal run -d scripts/evaluation/modal_moonshine_full_dev.py --step 5500
conda run --no-capture-output -n fi-bench modal run -d scripts/evaluation/modal_moonshine_full_dev.py --step 6500
```

The Modal workers write `predictions.csv`, `result.json`, `segments.jsonl`, and periodic status files under `experiments/moonshine_streaming_medium_full_b96_prefetch_v3/continued_from_step_004449/full_dev_eval_fast/step_{step}/main` on volume `sapc2-training-runs`. Their quick scores use the training probe's dual-reference normalizer. Once both finish, run `conda run --no-capture-output -n fi-bench python scripts/evaluation/finalize_moonshine_full_dev.py` to download the predictions and obtain exact local SCTK WER/CER against the prepared official Dev references.

`scripts/submission/download_moonshine_selected.py` downloads the complete saved model files for steps 5,500 and 6,500 and hashes each file. `scripts/submission/package_moonshine_track2.py` copies those files beside the five-method CPU `Model` class and makes two self-contained ZIPs. The class emits partial hypotheses by re-decoding a bounded growing audio window; the Hugging Face backend does not have the native incremental Moonshine ONNX runtime. The ZIPs therefore require real CPU throughput and latency verification before submission.

```bash
conda run --no-capture-output -n fi-bench python scripts/submission/download_moonshine_selected.py
conda run --no-capture-output -n fi-bench python scripts/submission/package_moonshine_track2.py
PYTHONPATH="$PWD/training_deps:$PWD/SAPC-template/utils" conda run --no-capture-output -n fi-bench python scripts/evaluation/local_moonshine_track2_latency.py --selection both
```

The local latency probe uses all 123 official streaming subset files, real-time 100 ms sending, a separate decoder thread, and CPU inference. It reports TTFT from MFA speech start, TTLT after oracle audio end, and WER/CER on that subset for each ZIP's `Model` class.

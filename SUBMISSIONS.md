# Local ASR submission files

## Track 2 packages built with the ONNX-only runtime (31 October 2026)

Rebuilt after the Codabench evaluation failed to import optimum (`ModuleNotFoundError: ORTModelForSpeechSeq2Seq`): `model.py` now runs the three ONNX graphs with onnxruntime directly and `setup.sh` installs only onnxruntime, numpy and tokenizers. Transcripts are identical to the previous packages (greedy 63/63, beam 4 100/100 on Dev recordings; Dev-300 WER/CER unchanged). Verified by unzipping and running the challenge's `local_decode.py` with a bare system Python (setup.sh builds the venv, model.py loads from it).

| Model | Final decode | Official full-Dev WER / CER | Size | Local ZIP |
| --- | --- | ---: | ---: | --- |
| Moonshine Tiny, SFT + SOAP + RL (27.09M) | beam 4 | 16.68 / 11.52 | 240 MB | `SAPC/runs/submissions/tiny_rl_step4446/submission_beam4.zip` |
| Moonshine Tiny, SFT + SOAP + RL (27.09M) | greedy | 18.57 / 12.73 | 240 MB | `SAPC/runs/submissions/tiny_rl_step4446/submission_beam1.zip` |
| m24, 2 epochs + RL (23.77M) | beam 4 | 19.69 / 13.62 | 216 MB | `SAPC/runs/submissions/m24_rl2_track2/submission_beam4.zip` |
| m15s2, 3 epochs + RL (14.63M) | beam 4 | 28.31 / 17.92 | 80 MB | `SAPC/runs/submissions/m15s2_rl2_track2/submission_beam4.zip` |

The tables below are the older (October 2026, first two weeks) index of legacy packages and are kept for reference.


Workspace: `/home/vanshnawander/Documents/speech-accessibility`

This index lists local ZIPs for Moonshine (Track 2, CPU streaming) and Parakeet (Track 1, unconstrained ASR). Metrics in the checkpoint tables are quick Dev500 scores, not official full-Dev or leaderboard scores.

## Best prepared submissions

| Model | Selection | Step | WER (%) | CER (%) | Local ZIP |
| --- | --- | ---: | ---: | ---: | --- |
| Parakeet | WER | 12000 | 14.0894 | 9.5287 | [artifacts/submission_ready/track1/parakeet_best_wer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track1/parakeet_best_wer_submission.zip) |
| Parakeet | CER | 11250 | 14.1760 | 9.4465 | [artifacts/submission_ready/track1/parakeet_best_cer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track1/parakeet_best_cer_submission.zip) |
| Moonshine | WER | 6000 | 15.2897 | 10.6810 | [artifacts/submission_ready/track2/best_wer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track2/best_wer_submission.zip) |
| Moonshine | CER | 7500 | 15.3963 | 10.4874 | [artifacts/submission_ready/track2/best_cer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track2/best_cer_submission.zip) |

## All Moonshine archives

| Step | Size (GB) | Verification | Absolute local path |
| ---: | ---: | --- | --- |
| 750 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step000750_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step000750_submission.zip) |
| 1250 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step001250_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step001250_submission.zip) |
| 3250 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step003250_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step003250_submission.zip) |
| 3500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step003500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step003500_submission.zip) |
| 4000 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step004000_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step004000_submission.zip) |
| 5500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step005500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step005500_submission.zip) |
| 6000 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step006000_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step006000_submission.zip) |
| 1250 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step001250_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step001250_submission.zip) |
| 3250 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step003250_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step003250_submission.zip) |
| 6000 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step006000_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step006000_submission.zip) |
| 6500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step006500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step006500_submission.zip) |
| 7000 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step007000_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step007000_submission.zip) |
| 7250 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step007250_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step007250_submission.zip) |
| 7500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step007500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step007500_submission.zip) |
| 6000 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step006000_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step006000_submission.zip) |
| 6500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step006500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step006500_submission.zip) |
| 7000 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step007000_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step007000_submission.zip) |
| 7500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step007500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step007500_submission.zip) |
| 10500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step010500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step010500_submission.zip) |
| 12500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step012500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261012_final/moonshine_step012500_submission.zip) |
| legacy | 0.991 | Legacy: CRC and weights/code checked; runtime provenance unavailable | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_streaming/best_wer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_streaming/best_wer_submission.zip) |
| legacy | 0.991 | Legacy: CRC and weights/code checked; runtime provenance unavailable | [/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_streaming/moonshine_streaming_best_cer.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_streaming/moonshine_streaming_best_cer.zip) |
| 7500 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track2/best_cer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track2/best_cer_submission.zip) |
| 6000 | 0.991 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track2/best_wer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track2/best_wer_submission.zip) |

## All Parakeet archives

| Step | Size (GB) | Verification | Absolute local path |
| ---: | ---: | --- | --- |
| legacy | 1.260 | Legacy: CRC and weights/code checked; runtime provenance unavailable | [/home/vanshnawander/Documents/speech-accessibility/artifacts/lora_l40s_b32_parallel_track1.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/lora_l40s_b32_parallel_track1.zip) |
| 6750 | 2.509 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261012_best_cer_cpu/parakeet_full_refinement_step006750_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261012_best_cer_cpu/parakeet_full_refinement_step006750_submission.zip) |
| 6281 | 2.509 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261012_best_so_far/parakeet_full_refinement_step006281_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261012_best_so_far/parakeet_full_refinement_step006281_submission.zip) |
| 7750 | 2.509 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261012_latest_best/parakeet_full_refinement_step007750_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261012_latest_best/parakeet_full_refinement_step007750_submission.zip) |
| 11250 | 2.509 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261013_best_cer_final/parakeet_full_refinement_step011250_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261013_best_cer_final/parakeet_full_refinement_step011250_submission.zip) |
| 9500 | 2.509 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261013_best_snapshot/parakeet_full_refinement_step009500_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261013_best_snapshot/parakeet_full_refinement_step009500_submission.zip) |
| 12000 | 2.509 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261013_best_wer_final/parakeet_full_refinement_step012000_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_refinement/submissions/20261013_best_wer_final/parakeet_full_refinement_step012000_submission.zip) |
| legacy | 1.254 | Legacy: CRC and weights/code checked; runtime provenance unavailable | [/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_ultra_merged_step004600_track1_ingestion_fixed.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/parakeet_ultra_merged_step004600_track1_ingestion_fixed.zip) |
| 11250 | 2.509 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track1/parakeet_best_cer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track1/parakeet_best_cer_submission.zip) |
| 12000 | 2.509 | Verified export hash, CRC, weights/code | [/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track1/parakeet_best_wer_submission.zip](/home/vanshnawander/Documents/speech-accessibility/artifacts/submission_ready/track1/parakeet_best_wer_submission.zip) |

## Incomplete downloads

The following retained partial files are not submissions. Use the complete step-named ZIPs listed above.

- `/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step004000_submission.pending.zip`
- `/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step005500_submission.pending.zip`
- `/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011/moonshine_step006000_submission.pending.zip`
- `/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step003250_submission.pending.zip`
- `/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step006000_submission.pending.zip`
- `/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step006500_submission.pending.zip`
- `/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step007000_submission.pending.zip`
- `/home/vanshnawander/Documents/speech-accessibility/artifacts/moonshine_refinement/submissions/20261011_evening/moonshine_step007250_submission.pending.zip`

## Training controls and resume audit

See [the training audit](docs/maintenance/PARAKEET_RESUME_AUDIT_20261013.md) for the cosine schedule, optimizer settings, checkpoint recovery, and current resume decision.

Archive checksums and structural verification are recorded in `artifacts/submission_inventory_20261013.json`. Older archives remain saved. Shared aliases may refer to the same physical file.

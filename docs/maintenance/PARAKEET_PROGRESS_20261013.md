# Parakeet review, October 13, 2026

Decision: keep training. The latest checked event was step 9590, in epoch 2,
with about 64.8 hours remaining for the full eight-epoch budget. No training
restart or optimizer/precision/batching change was made.

The fixed Dev500 sample has produced new best WER/CER at both 9000 and 9500
since the previously downloaded step-7750 snapshot. Improvement is modest
for WER and larger for CER. Train-probe and held-out NLL continue decreasing.

| Step | Train-probe NLL | Held-out NLL | WER (%) | CER (%) |
| --- | ---: | ---: | ---: | ---: |
| 7750 | 0.452837 | 0.382977 | 14.4921 | 9.7755 |
| 9000 | 0.439762 | 0.372974 | 14.4188 | 9.5778 |
| 9250 | 0.438080 | 0.370781 | 14.5685 | 9.6661 |
| 9500 | 0.435187 | 0.369316 | 14.3955 | 9.5282 |

From 7750 to 9500, WER improved by 0.0966 percentage points and CER by
0.2473 percentage points. Intervening Dev fluctuations did not establish a
sustained plateau: subsequent evaluations improved again. These are quick
dual-reference Dev500 scores, not official full-Dev scores. Full-Dev validation
of these new checkpoints remains unperformed.

Source evidence: `artifacts/parakeet_refinement/evaluation_history_20261013.json`
and the fresh `status.json` in the same directory. The status helper now exports
all compact evaluation records so future decisions can inspect the longer trend.

The best snapshot is packaged once using CPU only, under
`artifacts/parakeet_refinement/submissions/20261013_best_snapshot/`.
After verified download, `finalize_parakeet_submissions.py --current-tag
20261013_best_snapshot` selects the best completed local snapshots and updates
both ready submission names. Older step-named ZIPs stay saved. Each complete
archive contains full FP32 weights, tokenizer/configuration, `model.py`, and
`setup.sh`. No additional GPU is used for packaging or download.

Download and finalization completed. Both ready submission filenames now point
to the verified step-9500 archive. The initial transfer encountered a temporary
DNS error; the standalone file-transfer retry succeeded. SHA-256, ZIP layout,
and CRC checks passed, and older checkpoint archives remain saved locally.

# Downloaded Parakeet refinement: local full Dev

Two immutable selections were captured on 2026-10-14 from the running
`parakeet_ultra_refinement_v1/training/full_fit_fp32_v3/soap` experiment:

| Selection | Step | Dev500 WER | Dev500 CER |
|---|---:|---:|---:|
| Best WER, then CER | 20,750 | 13.2914% | 8.8987% |
| Best CER, then WER | 22,000 | 13.4374% | 8.8295% |

These are quick dual-reference Dev500 selection scores, not full-Dev official
scores. The remote training run is left running and may produce newer selections.

Both local full-Dev runs completed with 47,929 unique predictions and official
SCTK scoring:

| Step | Full Dev WER | Full Dev CER | Short WER | Long WER |
|---|---:|---:|---:|---:|
| 20,750 | 13.1912% | 9.0392% | 12.3836% | 13.7577% |
| 22,000 | **13.1171%** | **8.9874%** | 12.2939% | 13.6944% |

Step 22,000 is better on both full-Dev metrics despite step 20,750's lower
Dev500 selection WER. Short means <=8 seconds (34,463 recordings); long means
>8 seconds (13,466). Empty outputs (353 and 350 respectively) remain in scoring.
Both runs needed no OOM splitting and peaked at 4.182 GB on the local RTX 4050.
Inference took 1,059 and 1,035 seconds respectively, excluding CPU scoring.
Reports are `artifacts/parakeet_refinement_local_step020750/REPORT.md` and
`artifacts/parakeet_refinement_local_step022000/REPORT.md`.

ZIPs and selection reports are downloaded to
`artifacts/parakeet_refinement/submissions/20261014_best_wer` and
`artifacts/parakeet_refinement/submissions/20261014_best_cer`. Each archive includes
`model.py`, `setup.sh` and complete FP32 `base_model` assets (723 saved tensors).
Downloads require the remote archive SHA-256 and exact byte count. Extraction
verifies every member hash, rejects unsafe paths and preserves existing snapshots.

```bash
python scripts/submission/extract_parakeet_refinement.py 20261014_best_wer
python scripts/submission/extract_parakeet_refinement.py 20261014_best_cer
python scripts/evaluation/local_parakeet_refinement_dev.py benchmark \
  --checkpoint trained_models/parakeet_ultra/full_fit_fp32_v3/step_020750/base_model \
  --output artifacts/parakeet_refinement_local_step020750
python scripts/evaluation/local_parakeet_refinement_dev.py run \
  --checkpoint trained_models/parakeet_ultra/full_fit_fp32_v3/step_020750/base_model \
  --output artifacts/parakeet_refinement_local_step020750
```

Repeat `run` for step 022000 with its own output directory after the first model
has released the local GPU. Use the fi-bench Python; existing staged dependencies
are added without modifying the shared environment.

The local evaluator uses all 47,929 official Dev recordings from 124 speakers,
validating the source and prepared manifests, reference hashes and audio file
identities. It preserves FP32 master weights with BF16 autocast, matching the
refinement evaluator. Duration-sorted native TDT batches allow at most 32 records
and 96 padded audio seconds, with complete longer singletons. OOM batches bisect;
a failing singleton stops rather than dropping or truncating an example.
Native TDT encoder-derived stopping is retained with no external token cap.

Predictions are persisted after every batch and can resume only under identical
weights, data and inference settings. Official normalization, SCTK SGML/UNK
handling and clipped min-two-reference metrics produce overall, short (<=8 s)
and long (>8 s) WER and CER. Every ID, including empty output, must be present
before scoring. Finished outputs are `results.json` and `REPORT.md` per checkpoint.

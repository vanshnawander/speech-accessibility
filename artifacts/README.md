# Generated results and upload packages

This folder contains experiment evidence and generated files. Modify the source
templates and workflow scripts, then rebuild outputs through their entrypoints.
Existing logs and evaluation JSON remain in their original paths so reports and
checkpoint snapshots retain their provenance.

| Location | Purpose |
| --- | --- |
| [moonshine_streaming/SUBMISSION_RESULTS.md](moonshine_streaming/SUBMISSION_RESULTS.md) | Completed full Dev and CPU streaming comparison, package hashes, and validation scope |
| `moonshine_streaming/full_dev/step_005500/`, `step_006500/` | Official SCTK scores, ordered predictions, and segment progress |
| `moonshine_streaming/submission_best_*` | Generated staged Track 2 package contents |
| `moonshine_streaming/*track2.zip` | Self-contained Moonshine upload ZIPs |
| `parakeet_full_dev_step004600/` | Parakeet LoRA full Dev evaluation |
| `parakeet_merged_step004600/` | Merge equivalence and Track 1 wrapper smoke reports |
| `parakeet_full_followup/` | Full-finetuning followup, BF16 export, and evaluation reports |
| `streaming_parakeet/` | CPU RNNT streaming probes, thread benchmarks, and LoRA experiment results |
| `parakeet_best_snapshot/` | Historical adapter capture and consistency checks |
| Root `*.log`, `*_watch_status.json`, and `*_manifest.json` | Watcher histories, tool logs, and package manifests |

The recommended Moonshine ZIP is
[step 6500](moonshine_streaming/moonshine_streaming_best_cer_step006500_track2.zip).
The alternate [step 5500 ZIP](moonshine_streaming/moonshine_streaming_best_wer_step005500_track2.zip)
is also complete. The `best_wer` filename records the earlier Dev-200 selection;
step 6500 won both metrics on full Dev.

Files marked `stale_*` or containing `_stale_` are retained diagnostic history;
use the current checkpoint-specific `summary.json` and streaming report files.

# Submission workflows

All command paths are relative to the repository root. Use the `fi-bench` environment.

| File | Execution | Purpose |
| --- | --- | --- |
| [modal_cohere_hf_backup.py](modal_cohere_hf_backup.py) | Modal CPU CLI | Upload and hash-verify private Cohere checkpoint backups directly from Modal; optionally watch future snapshots. |
| [cohere_hf_backup_worker.py](cohere_hf_backup_worker.py) | Modal CPU worker | Pin recovery and evaluation snapshots, archive the frozen base and aggregate metadata, and verify private HF commits. |
| [package_cohere_local.py](package_cohere_local.py) | Offline local CPU CLI | Build and verify a Track 1 ZIP from an already-local merged Cohere model and matching full-Dev metrics; performs no downloads. |
| [finalize_cohere_submissions.py](finalize_cohere_submissions.py) | Offline local CPU CLI | Independently verify downloaded best-WER/CER ZIPs and full-Dev selection, extract both models, and publish simple upload filenames. |
| [modal_cohere_zip_delta.py](modal_cohere_zip_delta.py) | Modal CPU CLI | For identical selected models, capture only ZIP provenance/metadata differences after verifying both original archive hashes. |
| [reconstruct_cohere_twin_zip.py](reconstruct_cohere_twin_zip.py) | Offline local CPU CLI | Reuse downloaded shared weights to recreate the second selected ZIP; require an exact whole-file match to its independently runtime-tested remote SHA-256. |
| [cohere_lora_package_worker.py](cohere_lora_package_worker.py) | Modal worker | Verify fully merged LoRA submission ZIPs using actual setup dependencies and full-Dev metrics. |
| [watch_cohere_lora_completion.py](watch_cohere_lora_completion.py) | Local CPU watcher | Wait for verified completion and download selected Cohere ZIPs; respects a local-download pause marker when present. |
| [extract_parakeet_refinement.py](extract_parakeet_refinement.py) | Local CPU CLI | Extract downloaded full-refinement checkpoints into immutable step directories with every member SHA verified. |
| [cohere_package_worker.py](cohere_package_worker.py) | Modal worker | Build self-contained Cohere Track 1 ZIPs after official full-Dev scoring; verify member hashes and extracted-wrapper GPU predictions. |
| [check_parakeet_ingestion_imports.sh](check_parakeet_ingestion_imports.sh) | Local Docker CLI | Install a Parakeet submission in the pinned competition runtime and check `Model` import through its base interpreter, without using a GPU. |
| [download_moonshine_selected.py](download_moonshine_selected.py) | Local command; no options | Download and verify the two selected full-weight Moonshine checkpoints. |
| [download_parakeet_best.py](download_parakeet_best.py) | Local CLI | Capture a consistent, immutable copy of an active Parakeet run's best LoRA. |
| [download_verified_file.py](download_verified_file.py) | Local CPU CLI | Download one immutable Modal file in ordered blocks; require its known SHA-256 before publishing the destination. |
| [audit_current_readiness.py](audit_current_readiness.py) | Local CPU CLI | Inspect restore/evaluation logs, active workers, archive integrity, and competition-runtime evidence. |
| [finish_submission_readiness.py](finish_submission_readiness.py) | Local CPU CLI | Complete frozen candidate downloads, verify all seven packages in the offline competition image, and prepare named upload ZIPs. Leaves training active. |
| [finalize_modal_track1.py](finalize_modal_track1.py) | Local CLI | Download a finished Modal LoRA run and build a self-contained Track 1 ZIP. |
| [modal_export_full_bf16.py](modal_export_full_bf16.py) | Modal CLI | Export the full-weight step-300 Ultra checkpoint in its evaluated BF16 dtype. |
| [modal_competition_wheelhouse.py](modal_competition_wheelhouse.py) | Modal CPU CLI | Fetch and hash pinned Python 3.11 CPU dependency wheels for offline local Docker verification of the original setup script. |
| [modal_ipv4_cli.py](modal_ipv4_cli.py) | Local Modal CLI wrapper | Restrict HTTP transfer sockets to IPv4 for hosts with broken IPv6 routes; keeps TLS verification and SDK files unchanged. |
| [modal_merge_submission.py](modal_merge_submission.py) | Modal CLI | Merge the audited step-4600 LoRA and measure a chunk-fed GPU sample. |
| [modal_track1_submission_smoke.py](modal_track1_submission_smoke.py) | Modal L4 CLI | Run the actual Track 1 Model class with the evaluated full checkpoint and a real Dev WAV. |
| [modal_package_moonshine_candidates.py](modal_package_moonshine_candidates.py) | Modal CLI, `--tag` | Freeze best five saved WER/CER rankings, CPU-test complete models, build 5–10 ZIPs, and download with integrity checks. |
| [modal_retain_moonshine_wer.py](modal_retain_moonshine_wer.py) | Detached Modal CPU CLI | Preserve future best-WER weights from durable trainer generations without restarting the GPU trainer. |
| [verify_moonshine_candidate_archives.py](verify_moonshine_candidate_archives.py) | Local CPU Docker CLI | Exercise downloaded archives in the pinned competition runtime and check official SCTK scoring on one real record. |
| [package_full_step0300_track1.py](package_full_step0300_track1.py) | Local command; no options | Build and verify the self-contained full-fine-tuned Track 1 ZIP. |
| [package_merged_track1.py](package_merged_track1.py) | Local command; no options | Create and integrity-check the self-contained Codabench Track 1 ZIP. |
| [package_moonshine_track2.py](package_moonshine_track2.py) | Local command; no options | Build self-contained Track 2 ZIPs for the selected Moonshine checkpoints. |
| [parakeet_merge_worker.py](parakeet_merge_worker.py) | Modal worker | Audited LoRA merge, prediction equivalence, and real-time chunk input probe. |
| [smoke_moonshine_cpu.py](smoke_moonshine_cpu.py) | Local CPU CLI | Exercise both staged Moonshine checkpoints in spawned workers, including chunk generation, reset, callbacks, and segment boundaries. |

For a local CLI:

```bash
conda run --no-capture-output -n fi-bench python scripts/submission/<file>.py
```

For a Modal CLI:

```bash
conda run --no-capture-output -n fi-bench modal run scripts/submission/<file>.py
```

Local CLIs with an argument parser and Modal CLIs accept `--help`. Local commands
marked **no options** perform their documented work immediately; they have no help
or action parser. Worker and helper files are called by the corresponding entrypoints.

See [the root guide](../../README.md) and [development notes](../../docs/maintenance/DEVELOPMENT.md) for dependencies, data paths, and testing.
For the active Cohere private backup, download pause, and future offline ZIP
command, see [the Cohere backup guide](../../docs/guides/COHERE_PRIVATE_HF_BACKUP.md).

For the Parakeet ingestion dependency check (requires Docker and package downloads):

```bash
bash scripts/submission/check_parakeet_ingestion_imports.sh ultra_merged
```

The optional variant is `ultra_merged`, `ultra_lora`, or `ultra_full_step0300`.
Logs are saved under `artifacts/parakeet_ingestion_fix/`. This checks setup and
class imports; model initialization and predictions still require a CUDA GPU.

## Final Moonshine archives

Moonshine training ended at the user's request on October 12. Do not resume it.
The saved archive index is `artifacts/moonshine_refinement/submissions/README.md`.
`catalog_moonshine_archives.py` verifies every saved snapshot's archive checksum
and regenerates that index. Simple upload names live in
`artifacts/submission_ready/track2/`.

To repeat exact CPU competition checks for the final snapshot without touching
Parakeet training:

```bash
conda run --no-capture-output -n fi-bench python scripts/submission/finish_submission_readiness.py --tag 20261012_final --moonshine-only
```

These are CPU ingestion and one-record official scorer checks. Checkpoint
selection uses quick Dev500 metrics and does not establish full-Dev CPU accuracy.

## Parakeet best checkpoint archives

`modal_package_parakeet_refinement.py` packages an immutable best-WER or best-CER
Dev500 checkpoint and downloads its complete Track 1 ZIP. The publisher allocates
CPU only; it does not launch GPU inference or training. Use a new tag to freeze
a later snapshot, or reuse a tag to download the same immutable export.

```bash
conda run --no-capture-output -n fi-bench modal run scripts/submission/modal_package_parakeet_refinement.py --tag 20261012_best_cer_cpu --metric cer
conda run --no-capture-output -n fi-bench python scripts/submission/finalize_parakeet_submissions.py
```

The local finalizer verifies both current WER/CER archives and publishes
`artifacts/submission_ready/track1/parakeet_best_wer_submission.zip` and
`parakeet_best_cer_submission.zip`, with a README and verification report.
Each archive includes the full model weights, Model class, setup script, and
configuration/tokenizer files. These snapshots use quick Dev500 selection;
their full-Dev scores remain unmeasured.

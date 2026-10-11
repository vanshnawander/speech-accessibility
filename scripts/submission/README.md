# Submission workflows

All command paths are relative to the repository root. Use the `fi-bench` environment.

| File | Execution | Purpose |
| --- | --- | --- |
| [check_parakeet_ingestion_imports.sh](check_parakeet_ingestion_imports.sh) | Local Docker CLI | Install a Parakeet submission in the pinned competition runtime and check `Model` import through its base interpreter, without using a GPU. |
| [download_moonshine_selected.py](download_moonshine_selected.py) | Local command; no options | Download and verify the two selected full-weight Moonshine checkpoints. |
| [download_parakeet_best.py](download_parakeet_best.py) | Local CLI | Capture a consistent, immutable copy of an active Parakeet run's best LoRA. |
| [finalize_modal_track1.py](finalize_modal_track1.py) | Local CLI | Download a finished Modal LoRA run and build a self-contained Track 1 ZIP. |
| [modal_export_full_bf16.py](modal_export_full_bf16.py) | Modal CLI | Export the full-weight step-300 Ultra checkpoint in its evaluated BF16 dtype. |
| [modal_merge_submission.py](modal_merge_submission.py) | Modal CLI | Merge the audited step-4600 LoRA and measure a chunk-fed GPU sample. |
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

For the Parakeet ingestion dependency check (requires Docker and package downloads):

```bash
bash scripts/submission/check_parakeet_ingestion_imports.sh ultra_merged
```

The optional variant is `ultra_merged`, `ultra_lora`, or `ultra_full_step0300`.
Logs are saved under `artifacts/parakeet_ingestion_fix/`. This checks setup and
class imports; model initialization and predictions still require a CUDA GPU.

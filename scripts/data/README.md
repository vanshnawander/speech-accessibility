# Data workflows

All command paths are relative to the repository root. Use the `fi-bench` environment.

| File | Execution | Purpose |
| --- | --- | --- |
| [box_to_modal.py](box_to_modal.py) | Modal CLI | Resume the Box datasets into a Modal Volume, committing each completed file. |
| [modal_moonshine_data_audit.py](modal_moonshine_data_audit.py) | Modal CLI | Audit the exact Train/held-out/Dev files mounted in Moonshine training. |
| [modal_stage_moonshine_streaming.py](modal_stage_moonshine_streaming.py) | Modal CLI | Stage and checksum the already selected Moonshine Streaming Medium checkpoint. |
| [modal_stage_streaming_parakeet.py](modal_stage_streaming_parakeet.py) | Modal CLI | Stage NVIDIA's cache-aware streaming Parakeet family checkpoint on Modal. |
| [modal_training_data.py](modal_training_data.py) | Shared helper | Prepare SAPC2's nested tar archives and CSVs for the Parakeet trainers. |
| [refresh_box_modal_secret.py](refresh_box_modal_secret.py) | Local CLI | Publish the current local rclone Box token to the Modal box-rclone secret. |
| [verify_modal_data.py](verify_modal_data.py) | Local command; no options | Check the completed Box inventory in the research-release Modal Volume. |

For a local CLI:

```bash
conda run --no-capture-output -n fi-bench python scripts/data/<file>.py
```

For a Modal CLI:

```bash
conda run --no-capture-output -n fi-bench modal run scripts/data/<file>.py
```

Local CLIs with an argument parser and Modal CLIs accept `--help`. Local commands
marked **no options** perform their documented work immediately; they have no help
or action parser. Worker and helper files are called by the corresponding entrypoints.

See [the root guide](../../README.md) and [development notes](../../docs/maintenance/DEVELOPMENT.md) for dependencies, data paths, and testing.

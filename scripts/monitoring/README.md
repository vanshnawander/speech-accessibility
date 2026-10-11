# Monitoring workflows

All command paths are relative to the repository root. Use the `fi-bench` environment.

| File | Execution | Purpose |
| --- | --- | --- |
| [watch_modal_training.py](watch_modal_training.py) | Local CLI | Wait for a detached Modal training run and download/package its best adapter. |
| [watch_qwen_training.py](watch_qwen_training.py) | Local CLI | Download the final Qwen model when its detached Modal run completes. |

For a local CLI:

```bash
conda run --no-capture-output -n fi-bench python scripts/monitoring/<file>.py
```

Local CLIs with an argument parser and Modal CLIs accept `--help`. Local commands
marked **no options** perform their documented work immediately; they have no help
or action parser. Worker and helper files are called by the corresponding entrypoints.

See [the root guide](../../README.md) and [development notes](../../docs/maintenance/DEVELOPMENT.md) for dependencies, data paths, and testing.

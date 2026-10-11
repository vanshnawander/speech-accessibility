# Workflow scripts

| Group | Typical entrypoints | What runs |
| --- | --- | --- |
| [data](data/README.md) | `box_to_modal.py`, `modal_stage_moonshine_streaming.py` | Transfer, extract, stage, or inspect inputs |
| [training](training/README.md) | `modal_train_parakeet.py`, `modal_moonshine_streaming_train.py` | GPU training and periodic validation |
| [evaluation](evaluation/README.md) | `modal_moonshine_full_dev.py`, `local_moonshine_track2_latency.py` | Dev decoding, WER/CER, and latency measurements |
| [submission](submission/README.md) | `download_moonshine_selected.py`, `package_moonshine_track2.py` | Local checkpoint capture and upload ZIP creation |
| [monitoring](monitoring/README.md) | `watch_modal_training.py`, `watch_qwen_training.py` | Remote status polling and completion handling |

`modal_*.py` files generally define Modal apps and local entrypoints. Launch them
with `modal run scripts/<group>/<file>.py`, using `--help` to inspect their
arguments. Files ending in `_worker.py` contain the implementation called inside
Modal containers; their mounted `/runs`, `/prepared`, and model paths are remote
volume paths. Other scripts expose local CLI actions or shared training helpers.

[`_bootstrap.py`](_bootstrap.py) resolves local cross-folder imports and the
repository root. Uploaded workers retain the existing flat `/app` import layout.
See [development notes](../docs/maintenance/DEVELOPMENT.md) before adding workers.

# Development and path conventions

Use the `fi-bench` conda environment for local commands. Modal images and each
submission `setup.sh` own their dependency pins; Qwen uses a different stack from
the Transformers Parakeet and Moonshine trainers. Avoid replacing these with a
single shared installation recipe without testing the affected model families.
Local download and watcher helpers resolve the Modal executable beside the active
Python interpreter, so launch them through `conda run -n fi-bench`.

## Source layout

Choose a workflow group under `scripts/` based on what the command does:
data preparation, training, evaluation, submission, or monitoring. Keep the
Modal entrypoint near its worker. Shared functions are documented at their
definition; CLI entrypoints state which action starts training or inference.

The local bootstrap resolves the repository from the source location, rather
than the caller's current directory, and exposes helpers from all workflow
groups. `ROOT` and `HERE` defaults therefore still refer to the repository.
Remote workers skip this bootstrap: their existing `/app` helper imports and
mounted volume paths remain valid.

Modal image declarations must use the relocated **local** upload path, for
example `HERE / "scripts/evaluation/quick_dev_eval.py"`, while retaining the
**remote** destination `/app/quick_dev_eval.py`. When a worker uses a new helper,
add that helper to the image's local uploads as well as its Python imports.

## Runtime files

Keep large datasets, checkpoints, manifests, and completed evaluation reports at
their established locations unless you also migrate their absolute path
metadata. Some saved snapshots use SHA-256 values to identify exactly which
model and manifest were evaluated. Historical JSON and logs are evidence and
should not be rewritten merely to update a source-file location.

`config/box.env` is private and retains mode 0600. The refresh helper reads the
authenticated local rclone configuration and updates the Modal secret only with
`--publish-modal`. Do not put credentials in guides or generated indexes.

## Submissions

Edit `submissions/track1/.../model.py` or `submissions/track2/moonshine/model.py`.
Preserve the competition's exact class and method names. These files locate
weights relative to their own packaged location, so they need no workflow
bootstrap. Rebuild ZIPs through `scripts/submission/`; generated staging folders
under `artifacts/` are outputs.

Changing source documentation does not rewrite existing upload ZIPs. Checkpoint
weight hashes and completed Dev metrics stay associated with the evaluated
model. Before releasing a newly rebuilt ZIP, verify required members, archive
integrity, checkpoint hashes, model loading, and the relevant inference API.

## Verification

```bash
conda run --no-capture-output -n fi-bench python -m pytest tests -q
```

For a changed local CLI, also run `--help` from another working directory to
verify its root resolution. For a changed Modal app, inspect its local command
with `modal run scripts/<group>/<file>.py --help` before launching a job. The
repository path tests check every image upload source without contacting Modal.

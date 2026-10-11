# Local configuration

`box.env` contains the private Box OAuth configuration used for data transfer.
It is ignored by version control and retains its restricted file permissions.

Refresh it from the authenticated local rclone configuration with:

```bash
conda run --no-capture-output -n fi-bench python scripts/data/refresh_box_modal_secret.py
```

Add `--publish-modal` when you intend to update the Modal `box-rclone` secret.
The helper writes `config/box.env` relative to the repository, so it can be run
from any working directory. See `../docs/guides/MODAL_DATA_AND_TRAINING_PLAN.md`
for the data volumes and transfer workflow.

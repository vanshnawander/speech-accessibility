"""Publish the current local rclone Box token to the Modal box-rclone secret."""

# Local workflows live in purpose-specific folders; Modal uploads helpers flat under /app.
import sys as _sys
from pathlib import Path as _Path

_source_root = _Path(__file__).resolve().parent.parent
if (_source_root / "_bootstrap.py").is_file() and _source_root.name == "scripts":
    _sys.path.insert(0, str(_source_root))
    from _bootstrap import configure_local_imports as _configure_local_imports
    _PROJECT_ROOT = _configure_local_imports()
else:
    _PROJECT_ROOT = _Path(__file__).resolve().parent


import argparse
import configparser
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


# Resolve Modal beside the active Python interpreter (fi-bench for local commands).
MODAL = Path(sys.executable).with_name("modal")
RCLONE_CONFIG = Path.home() / ".config/rclone/rclone.conf"
BOX_ENV = _PROJECT_ROOT / "config/box.env"


def main() -> None:
    """Refresh the private local Box env file from rclone; publish to Modal only when --publish-modal is set."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish-modal", action="store_true")
    args = parser.parse_args()

    # Confirm OAuth works before publishing the token. Rclone may refresh it here.
    subprocess.run(["rclone", "lsd", "box:"], check=True, capture_output=True)

    config = configparser.ConfigParser(interpolation=None)
    if not config.read(RCLONE_CONFIG) or "box" not in config:
        raise RuntimeError("No local Box remote was found in rclone.conf")
    token = config["box"].get("token")
    if config["box"].get("type") != "box" or not token:
        raise RuntimeError("The local Box remote has no OAuth token")
    json.loads(token)

    # Keep the existing local env file in sync without leaving a world-readable token.
    with tempfile.NamedTemporaryFile(
        mode="w", prefix=".box.env-", dir=BOX_ENV.parent, delete=False
    ) as temp:
        temp.write(f"RCLONE_CONFIG_BOX_TYPE=box\nRCLONE_CONFIG_BOX_TOKEN='{token}'\n")
        temp_path = Path(temp.name)
    temp_path.chmod(0o600)
    os.replace(temp_path, BOX_ENV)

    print("Updated box.env from the local Box login.")

    if args.publish_modal:
        # Modal reads this private temporary file; no credentials enter shell history.
        with tempfile.TemporaryDirectory(prefix="box-modal-secret-") as directory:
            path = Path(directory) / "secret.json"
            path.write_text(json.dumps({
                "RCLONE_CONFIG_BOX_TYPE": "box",
                "RCLONE_CONFIG_BOX_TOKEN": token,
            }))
            path.chmod(0o600)
            subprocess.run(
                [MODAL, "secret", "create", "box-rclone", "--from-json", str(path), "--force"],
                check=True,
            )
        print("Updated Modal box-rclone secret.")


if __name__ == "__main__":
    main()

"""Resume the Box datasets into a Modal Volume, committing each completed file."""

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


import json
import os
import re
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

import modal


app = modal.App("box-to-modal")
volume = modal.Volume.from_name("research-release", create_if_missing=False)
image = (
    modal.Image.debian_slim()
    .apt_install("curl", "ca-certificates", "unzip")
    .run_commands("curl https://rclone.org/install.sh | bash")
)

DATASETS = ("SAPC2-train-dev", "SpeechAccessibility_Research_Release")
MOUNT = Path("/data")


def rclone(
    *args: str, capture: bool = False, stdin_data: str | None = None
) -> subprocess.CompletedProcess:
    """Run rclone with optional captured output; propagate failures without exposing OAuth tokens."""
    try:
        return subprocess.run(
            ["rclone", *args], check=True, text=True,
            capture_output=capture, input=stdin_data,
        )
    except subprocess.CalledProcessError as error:
        if error.stderr:
            print(error.stderr, flush=True)
        raise


def prepare_rclone_config(directory: str) -> None:
    """Let successive rclone processes share Box's rotating refresh token."""
    token = os.environ.pop("RCLONE_CONFIG_BOX_TOKEN")
    box_type = os.environ.pop("RCLONE_CONFIG_BOX_TYPE", "box")
    if box_type != "box" or not isinstance(json.loads(token), dict):
        raise ValueError("Invalid Box configuration in the Modal secret")
    config = Path(directory) / "rclone.conf"
    config.write_text(f"[box]\ntype = box\ntoken = {token}\n")
    config.chmod(0o600)
    os.environ["RCLONE_CONFIG"] = str(config)


def remote_files(dataset: str) -> list[dict]:
    """List regular Box files and their sizes for one dataset using the current OAuth configuration."""
    result = rclone(
        "lsjson", f"box:{dataset}", "--recursive", "--files-only", capture=True
    )
    files = json.loads(result.stdout)
    if not isinstance(files, list):
        raise ValueError(f"Unexpected Box inventory for {dataset}")
    return sorted(files, key=lambda item: item["Path"])


def safe_relative_path(raw_path: str) -> PurePosixPath:
    """Validate a Box inventory path before joining it to the mounted volume; reject traversal."""
    path = PurePosixPath(raw_path)
    if path.is_absolute() or not path.parts or any(part in (".", "..") for part in path.parts):
        raise ValueError(f"Unsafe Box path: {raw_path!r}")
    return path


def remove_stale_partials(destination: Path) -> None:
    """Remove only rclone temp files for this exact source filename."""
    pattern = re.compile(rf"^{re.escape(destination.name)}\.[0-9a-f]{{8}}\.partial$")
    removed = False
    for candidate in destination.parent.iterdir():
        if candidate.is_file() and pattern.fullmatch(candidate.name):
            print(f"Removing incomplete transfer: {candidate}", flush=True)
            candidate.unlink()
            removed = True
    if removed:
        volume.commit()


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("box-rclone")],
    volumes={str(MOUNT): volume},
    cpu=4,
    memory=8192,
    # This Modal workspace currently requires at least 512 GiB per function.
    ephemeral_disk=768 * 1024,
    timeout=24 * 60 * 60,
)
def download(probe_only: bool = False):
    """Initialize an isolated rclone configuration and transfer or probe the Box datasets on Modal."""
    with tempfile.TemporaryDirectory(prefix="box-rclone-") as config_directory:
        prepare_rclone_config(config_directory)
        return download_with_config(probe_only)


def download_with_config(probe_only: bool):
    """Resume dataset downloads, verify file sizes, and commit completed files to research-release."""
    total_files = 0
    total_bytes = 0
    inventories = {}
    for dataset in DATASETS:
        files = remote_files(dataset)
        inventories[dataset] = files
        size = sum(int(item["Size"]) for item in files)
        total_files += len(files)
        total_bytes += size
        print(f"Box {dataset}: {len(files)} files, {size:,} bytes", flush=True)

    if probe_only:
        print("Box inventory succeeded; no files changed.", flush=True)
        return

    print(f"Total: {total_files} files, {total_bytes:,} bytes", flush=True)
    done = 0
    for dataset, files in inventories.items():
        for item in files:
            relative = safe_relative_path(item["Path"])
            destination = MOUNT / dataset / Path(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            remove_stale_partials(destination)

            print(f"[{done + 1}/{total_files}] {dataset}/{relative}", flush=True)
            rclone(
                "copy", f"box:{dataset}", str(MOUNT / dataset),
                "--files-from0", "-",
                "--retries", "10",
                "--low-level-retries", "20",
                "--multi-thread-streams", "1",
                "--stats", "30s",
                "--stats-one-line",
                "--progress",
                stdin_data=relative.as_posix() + "\0",
            )
            actual_size = destination.stat().st_size
            expected_size = int(item["Size"])
            if actual_size != expected_size:
                raise RuntimeError(
                    f"Size mismatch for {destination}: {actual_size} != {expected_size}"
                )
            volume.commit()
            done += 1
            print(f"Committed [{done}/{total_files}] {destination}", flush=True)

    print(f"ALL DOWNLOADS COMPLETE: {done} files", flush=True)


@app.local_entrypoint()
def main(probe_only: bool = False):
    """Launch the Modal download worker; probe_only checks access without transferring the full inventory."""
    download.remote(probe_only=probe_only)

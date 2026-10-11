#!/usr/bin/env python3
"""Wait for a detached Modal training run and download/package its best adapter."""

from __future__ import annotations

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
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from finalize_modal_track1 import MODAL, ROOT, VOLUME, finalize


def write_status(path: Path, **fields: object) -> None:
    """Atomically publish watcher status with UTC time and the supplied progress fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".next.json")
    pending.write_text(json.dumps({"updated_utc": datetime.now(timezone.utc).isoformat(),
                                   **fields}, indent=2) + "\n")
    os.replace(pending, path)


def main() -> None:
    """Poll Parakeet training completion, update local watcher status, and finalize a completed Track 1 run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="lora_l40s_b32_parallel")
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--max-hours", type=float, default=24)
    args = parser.parse_args()
    if args.poll_seconds < 30 or args.max_hours <= 0:
        raise ValueError("Invalid poll interval or maximum wait")
    remote = f"main/finetuning_runs/{args.run_name}"
    status = ROOT / "artifacts" / f"{args.run_name}_watch_status.json"
    deadline = time.monotonic() + args.max_hours * 3600
    failures = 0
    while time.monotonic() < deadline:
        result = subprocess.run(
            [str(MODAL), "volume", "ls", VOLUME, remote],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and f"{remote}/comparison.json" in result.stdout:
            try:
                artifact = finalize(args.run_name)
            except Exception as error:
                failures += 1
                write_status(status, state="finalize_retry", attempts=failures,
                             error=str(error))
                if failures >= 3:
                    raise
            else:
                write_status(status, state="complete", artifact=str(artifact))
                return
        else:
            write_status(status, state="waiting", last_listing_exit=result.returncode,
                         last_listing_error=result.stderr[-500:])
        time.sleep(args.poll_seconds)
    write_status(status, state="timed_out", max_hours=args.max_hours)
    raise TimeoutError(f"Modal run did not finish within {args.max_hours} hours")


if __name__ == "__main__":
    main()

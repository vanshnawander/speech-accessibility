"""Check the completed Box inventory in the research-release Modal Volume."""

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


from collections import defaultdict

import modal
from modal.volume import FileEntryType


EXPECTED = {
    "SAPC2-train-dev": (11, 98_684_802_673),
    "SpeechAccessibility_Research_Release": (40, 623_013_717_842),
}


def main() -> None:
    """Compare research-release file counts and byte totals with the expected downloaded inventory."""
    volume = modal.Volume.from_name("research-release", create_if_missing=False)
    actual = defaultdict(lambda: [0, 0])
    partials = []
    for dataset in EXPECTED:
        for entry in volume.iterdir(f"/{dataset}", recursive=True):
            if entry.type != FileEntryType.FILE:
                continue
            if entry.path.endswith(".partial"):
                partials.append((entry.path, entry.size))
            else:
                actual[dataset][0] += 1
                actual[dataset][1] += entry.size

    complete = True
    for dataset, expected in EXPECTED.items():
        count, size = actual[dataset]
        print(f"{dataset}: {count}/{expected[0]} files; {size:,}/{expected[1]:,} bytes")
        complete &= (count, size) == expected
    print(f"Incomplete .partial files: {len(partials)}")
    for path, size in partials:
        print(f"  {path} ({size:,} bytes)")
    if not complete or partials:
        raise SystemExit("Modal Volume does not yet match the Box inventory")
    print("Verified: all 51 files and 721,698,520,515 bytes are present.")


if __name__ == "__main__":
    main()

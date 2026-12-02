#!/usr/bin/env python3
"""Extract Speech Accessibility's nested tar archives without staging tar copies."""

import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile


def target_path(root: Path, name: str) -> Path:
    rel = PurePosixPath(name)
    if rel.is_absolute() or not rel.parts or any(p in ("", ".", "..") for p in rel.parts):
        raise ValueError(f"Unsafe archive member: {name!r}")
    return root.joinpath(*rel.parts)


def write_member(root: Path, member: tarfile.TarInfo, source) -> bool:
    dest = target_path(root, member.name)
    if member.isdir():
        dest.mkdir(parents=True, exist_ok=True)
        return False
    if not member.isfile():
        raise ValueError(f"Unsupported archive member: {member.name!r} ({member.type!r})")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == member.size:
        return False
    if dest.exists() and not dest.is_file():
        raise ValueError(f"Destination is not a file: {dest}")
    partial = dest.with_name(dest.name + ".partial")
    try:
        with open(partial, "wb") as output:
            shutil.copyfileobj(source, output, 4 * 1024 * 1024)
        if partial.stat().st_size != member.size:
            raise IOError(f"Incomplete file: {member.name}")
        os.replace(partial, dest)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return True


def extract(archive: Path, root: Path) -> None:
    count = 0
    written = 0
    with tarfile.open(archive, mode="r|") as outer:
        for member in outer:
            if member.name.endswith(".tar") and member.isfile():
                target_path(root, member.name)
                nested_file = outer.extractfile(member)
                if nested_file is None:
                    raise IOError(f"Cannot read nested archive: {member.name}")
                with nested_file, tarfile.open(fileobj=nested_file, mode="r|") as nested:
                    for item in nested:
                        if item.isfile():
                            source = nested.extractfile(item)
                            if source is None:
                                raise IOError(f"Cannot read: {item.name}")
                            with source:
                                written += write_member(root, item, source)
                        else:
                            write_member(root, item, None)
                count += 1
                print(f"{archive.name}: nested {count}: {member.name}; files written {written}", flush=True)
            elif member.isfile():
                source = outer.extractfile(member)
                if source is None:
                    raise IOError(f"Cannot read: {member.name}")
                with source:
                    written += write_member(root, member, source)
            else:
                write_member(root, member, None)
    print(f"DONE {archive.name}: {count} nested archives; {written} files written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    extract(args.archive, args.destination)

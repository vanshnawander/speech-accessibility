Yes — the transfer basically completed, but the container ran out of writable disk while finishing one of the last files.

The key error is:

```text
write ...partial: no space left on device
```

and then:

```text
565.024 GiB / 565.024 GiB, 100%
```

That `100%` means rclone had attempted/transferred the expected byte count; it does **not** guarantee every destination file was successfully finalized. One or more large `.tar` files were still being written as temporary `.partial` files when the filesystem filled up.

Your Box credentials are fine. The network transfer is fine. The failure is on the Modal side.

### Why this can happen even though `/data` is a Modal Volume

Modal Volumes are persistent storage, but changes written through a mounted Volume are not immediately visible globally; they are committed/synchronized as part of the Volume mechanism. Modal also gives Functions configurable ephemeral disk via the `ephemeral_disk=` parameter. :chatgpt-content-reference{index="0"}

Your current function probably looks approximately like:

```python
@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("box-rclone")],
    cpu=4,
    memory=8192,
    timeout=24 * 60 * 60,
)
```

For a **565+ GiB transfer in one invocation**, you're accumulating far too much filesystem state before committing. You currently only commit after the entire folder finishes.

That means this:

```python
run_rclone(...565 GB...)
volume.commit()
```

is the weak point.

## First: don't delete anything

A lot of the data may already be safely in your Volume, especially because your first folder was committed separately.

Check:

```bash
modal volume ls research-release
```

and:

```bash
modal volume ls research-release SpeechAccessibility_Research_Release
```

You should see many files already there.

The Modal CLI officially lets you inspect Volume contents with `modal volume ls`. :chatgpt-content-reference{index="1"}

## Best fix: transfer in smaller chunks and commit between them

I would **not** solve this by allocating a 700 GB ephemeral disk and again attempting the entire dataset in one transaction.

Instead, your Box structure already contains:

```text
SpeechAccessibility_Research_Release/
└── Original/
    └── Train/
        ├── SpeechAccessibility_2026-04-08_001.tar
        ├── ...
        ├── SpeechAccessibility_2026-04-08_021.tar
```

So copy files in batches and call:

```python
volume.commit()
```

frequently.

For example, change the transfer function to copy **one top-level directory at a time**, or even one large `.tar` at a time.

A particularly robust solution is this:

```python
import modal
import subprocess

app = modal.App("box-to-modal")

volume = modal.Volume.from_name(
    "research-release",
    create_if_missing=False,
)

image = (
    modal.Image.debian_slim()
    .apt_install("curl", "ca-certificates", "unzip")
    .run_commands("curl https://rclone.org/install.sh | bash")
)


@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("box-rclone")],
    cpu=4,
    memory=8192,

    # Give rclone temporary working room.
    ephemeral_disk=100 * 1024,   # 100 GiB

    timeout=24 * 60 * 60,
)
def download():

    source = "box:SpeechAccessibility_Research_Release"
    dest = "/data/SpeechAccessibility_Research_Release"

    subprocess.run(
        [
            "rclone",
            "copy",
            source,
            dest,

            "--transfers", "4",
            "--checkers", "8",

            "--retries", "10",
            "--low-level-retries", "20",

            "--stats", "30s",
            "--stats-one-line",

            # Important for your large tar files:
            "--multi-thread-streams", "1",
        ],
        check=True,
    )

    volume.commit()
```

But this still commits only at the end, so for your dataset I'd go one step further.

### Better: list the large files and copy them one at a time

```python
import modal
import subprocess
import json

app = modal.App("box-to-modal")

volume = modal.Volume.from_name(
    "research-release",
    create_if_missing=False,
)

image = (
    modal.Image.debian_slim()
    .apt_install("curl", "ca-certificates", "unzip")
    .run_commands("curl https://rclone.org/install.sh | bash")
)


@app.function(
    image=image,
    volumes={"/data": volume},
    secrets=[modal.Secret.from_name("box-rclone")],
    cpu=4,
    memory=8192,
    ephemeral_disk=100 * 1024,
    timeout=24 * 60 * 60,
)
def download():

    remote_root = "box:SpeechAccessibility_Research_Release"
    local_root = "/data/SpeechAccessibility_Research_Release"

    # Get every file recursively.
    result = subprocess.run(
        [
            "rclone",
            "lsjson",
            remote_root,
            "--recursive",
            "--files-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    files = json.loads(result.stdout)

    print(f"Found {len(files)} files")

    for i, item in enumerate(files, 1):

        relative_path = item["Path"]

        source = f"{remote_root}/{relative_path}"
        destination = f"{local_root}/{relative_path}"

        print(
            f"\n[{i}/{len(files)}] "
            f"Copying {relative_path}"
        )

        subprocess.run(
            [
                "mkdir",
                "-p",
                destination.rsplit("/", 1)[0],
            ],
            check=True,
        )

        subprocess.run(
            [
                "rclone",
                "copyto",
                source,
                destination,

                "--retries", "10",
                "--low-level-retries", "20",

                # Avoid rclone making several concurrent
                # streams into one gigantic tar file.
                "--multi-thread-streams", "1",

                "--stats", "30s",
            ],
            check=True,
        )

        # Persist after every individual file.
        volume.commit()

        print(f"Committed: {relative_path}")
```

This is much safer for a dataset containing very large `.tar` archives.

Modal documents `commit()` as the operation that persists modifications made through the mounted Volume. :chatgpt-content-reference{index="2"}

### Why I added `--multi-thread-streams 1`

Your error says:

```text
multi-thread copy: failed to write chunk
```

Rclone uses multiple threads for sufficiently large files. On local-like destinations, rclone can preallocate the destination file and have threads write different portions directly. :chatgpt-content-reference{index="3"}

That's great for throughput, but for huge `.tar` files plus limited scratch space it isn't what I'd optimize for.

You can even disable multi-thread copying entirely:

```text
--multi-thread-streams 0
```

I would probably start with:

```text
--multi-thread-streams 1
```

for this migration.

## What about the partial file?

This file:

```text
SpeechAccessibility_2026-04-08_021.tar.a0100f37.partial
```

is an incomplete temporary file.

Don't worry about it.

On the next `rclone copy`, rclone will re-evaluate the destination. The incomplete `.partial` is not the correctly named final object.

You can inspect for these:

```bash
modal volume ls \
  research-release \
  SpeechAccessibility_Research_Release/Original/Train
```

If that `.partial` was actually committed, it can later be deleted. But first check what persisted.

## The `565.024 GiB / 565.024 GiB` is also telling us something important

Your research release alone appears to be approximately **565 GiB**, not ~400 GB as we initially thought.

And you also have:

```text
SAPC2-train-dev
```

separately.

So your total dataset may be substantially above 565 GiB.

Before restarting, run locally:

```bash
rclone size "box:SAPC2-train-dev"
```

and:

```bash
rclone size "box:SpeechAccessibility_Research_Release"
```

I'd like you to check those two numbers because they determine how close you are to Modal's free Volume allowance.

## Most importantly: you probably haven't lost the whole transfer

Your traceback essentially says:

```text
Box                     Modal
────────────────────────────────────

first ~565 GB   ──────► mostly copied

..._021.tar
                  └──► FAILED while finishing
                       because disk filled
```

Then Python saw:

```python
subprocess.run(..., check=True)
```

and since rclone returned exit code `1`, Python raised:

```text
CalledProcessError
```

That bottom half of the traceback is just **Python propagating the rclone failure**.

It is not a separate problem.

The real root cause is only:

```text
no space left on device
```

### What I'd do now

First run:

```bash
modal volume ls research-release
```

and:

```bash
rclone size "box:SpeechAccessibility_Research_Release"
```

Then change the script so that **each large tar/file gets copied and committed independently**.

I would **not restart the original 565 GB one-shot job as-is**. The copy is resumable, but because your design waits until the entire directory finishes before `volume.commit()`, you'll likely hit the same storage-pressure problem again. :chatgpt-content-reference{index="4"}

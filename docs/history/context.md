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


## October 11, 2026: user-requested pause

Training, packaging, downloads and verification were paused. See [the current pause handoff](../maintenance/PAUSED_TRAINING_20261011.md) before resuming; it supersedes older run IDs and instructions. Do not restart jobs until the user asks.

## October 12, 2026: resumed at user request

The user requested continuation and ready submission ZIPs, then a complete check.
Moonshine resumed from update 10800 in app `ap-wCyWGccnay8Mwmjk5RJBvx`;
Parakeet resumed the existing FP32 SOAP state from update 1600 in
`ap-bWxaT0BwirUCg6WhQNLa2Y`. Both have active L40S workers; do not restart them
again while active. CPU best-WER retention also resumed.

Downloads revealed incomplete sparse files and a malformed Track 1 destination.
The new ordered, bounded-prefetch downloader publishes a file only after its
known SHA-256 passes. `finish_submission_readiness.py` completes the frozen
seven-candidate Moonshine snapshot, exact competition CPU checks, Track 1 full
package, and named upload aliases. Failed partial files are not submission-ready.
The actual Track 1 Model class passed a real-WAV L4 CUDA/BF16 smoke test;
evidence is `artifacts/parakeet_full_followup/submission_class_smoke.json`.
Five Parakeet tests and six Moonshine tests passed in the overall recheck.
Current status and package verification are recorded under `artifacts/`.

## October 12, 2026: Moonshine training ended

The user explicitly ended Moonshine after its metrics stopped improving.
Training app `ap-wCyWGccnay8Mwmjk5RJBvx` and WER-retention watcher
`ap-VzUpq3WPwFDrvpUe1Eepzn` are stopped with zero tasks; shutdown evidence is
`artifacts/moonshine_refinement/apps_after_stop_20261012.json`.
**Do not resume Moonshine.** Parakeet `ap-bWxaT0BwirUCg6WhQNLa2Y` remains active.

All seven October 11 evening ZIPs are locally saved and SHA/CRC verified.
Simple upload aliases are `artifacts/submission_ready/track2/best_wer_submission.zip`
(step 6000) and `best_cer_submission.zip` (step 7500). Each contains full weights,
Model class, setup script, and tokenizer/configuration files. Ranking uses quick
Dev500 metrics, not full-Dev CPU streaming scores.

Final later checkpoints are saved in the `20261012_final` snapshot.
See `final_packaging_20261012.log` and `final_verification_20261012.log` under
`artifacts/moonshine_refinement/`. All three snapshots are completely saved:
20 ZIP entries representing 13 unique checkpoint archives, checksum-verified
in `submissions/local_inventory.json` and indexed by `submissions/README.md`.
The final six candidates (6000, 6500, 7000, 7500, 10500, 12500) passed exact
competition-image CPU inference and official one-record scoring; evidence is
`submissions/20261012_final/competition_verification.json`.
Simple best-WER/CER aliases are ready in `artifacts/submission_ready/track2/`.
Exact local CPU scoring needed `torchmetrics==1.8.2` in fi-bench and
sequential `utt000001` smoke-reference IDs matching the official scorer;
all corrected one-record scoring checks passed. This does not establish a fix
for the hosted blank-score issue, whose scoring output remains unavailable.

## October 12, 2026: Parakeet best snapshots downloaded; CPU packaging

Parakeet remains in `ap-bWxaT0BwirUCg6WhQNLa2Y` on L40S. Latest checked
durable update was 7784, epoch 2. Evaluation 7750 improved to WER 14.4921%
and CER 9.7755% on the fixed quick-scored Dev500 sample; train-probe NLL
0.452837 and held-out NLL 0.382977 continue decreasing. Both best upload
names now select the same step-7750 full checkpoint. Full-Dev evaluation of
these new weights is not done. The eight-epoch remaining ETA was 67.92 hours.

Complete, checksum/CRC-verified ZIP snapshots are locally saved under
`artifacts/parakeet_refinement/submissions/`:

- `20261012_best_so_far/`: step 6281, earlier best WER.
- `20261012_best_cer_cpu/`: step 6750, earlier best CER.
- `20261012_latest_best/`: step 7750, best on both metrics at this snapshot.

Ready upload files are `artifacts/submission_ready/track1/parakeet_best_wer_submission.zip`
and `parakeet_best_cer_submission.zip`. Both are hard links to the same verified
step-7750 ZIP. Older step-named archives remain saved. Each ZIP contains full
FP32 weights plus Model/setup/tokenizer/config files; inference uses FP32 master
weights with BF16 autocast, matching the training Dev decoder. Verification is
in `artifacts/submission_ready/track1/parakeet_verification.json`.

The user requested CPU-only download/packaging. Both earlier L4 packaging apps
were stopped, and `modal_package_parakeet_refinement.py` now allocates CPU only.
Do not add GPU checks to ordinary packaging. The earlier WER snapshot passed
two real-WAV wrapper/native parity checks before this change; later CPU exports
verify safetensors metadata and complete file/member/archive integrity.

A 15-second live sample measured 71.87% mean L40S utilization, frequent 100%
samples, and 35.42 GiB occupied memory. Raw observations are in
`artifacts/parakeet_refinement/gpu_utilization_measured_20261012.json`;
the detailed progress report is `docs/maintenance/PARAKEET_PROGRESS_20261012.md`.
No precision, batching, or optimizer change was applied to the active training
run. TF32 benchmarking was deferred to honor the user's packaging focus.
The user manually canceled the separate H100 job; do not resume it.

## October 13, 2026: fine-tuning still helps; step 9500 saved locally

The user requested a quality check and stopping if training no longer helps.
The complete evaluation history showed new best Dev500 scores at both 9000
and 9500, with decreasing Train-probe and held-out NLL throughout 7750–9500.
Decision: continue the existing L40S run; no restart or training configuration
change. The checked event was step 9590, epoch 2, ETA about 64.8 hours for the
eight-epoch budget. Step 9500 WER is 14.3955%, CER 9.5282%, train-probe NLL
0.435187, held-out NLL 0.369316. These remain quick Dev500 metrics, not full-Dev.

The new snapshot was CPU-packaged and downloaded to
`artifacts/parakeet_refinement/submissions/20261013_best_snapshot/`.
A temporary DNS failure interrupted the initial download; standalone retry
succeeded, with SHA-256/layout/CRC verified. Both ready upload aliases in
`artifacts/submission_ready/track1/` now point to the same step-9500 full-weight
ZIP. All older step-named archives remain saved. No extra GPU was launched.

Evidence: `artifacts/parakeet_refinement/evaluation_history_20261013.json`,
`docs/maintenance/PARAKEET_PROGRESS_20261013.md`, and the ready-directory
`parakeet_verification.json`. The status helper now returns the compact complete
evaluation history for each run as well as the latest three detailed evaluations.

## October 13, 2026: all submission paths indexed; audited Parakeet resume

The user requested current local ZIPs, a Markdown file listing all Moonshine
and Parakeet submission paths, a cosine/control audit, and resuming the stopped
run if reliable and still improving. Best WER step 12000 and best CER step
11250 were CPU-packaged, fully downloaded, hash/CRC verified, and published
under the existing ready Track 1 names. Their Dev500 scores are WER 14.0894%
(12000) and CER 9.4465% (11250). Older checkpoints remain saved.
`SUBMISSIONS.md` indexes 34 local archive paths, 23 unique physical archives,
and separately lists eight incomplete downloads. Verification data are in
`artifacts/submission_inventory_20261013.json`.

The prior training app had zero tasks and was closed. The provider stop reason
was not recovered; the code had an unbounded full-Train loss pass before the
epoch checkpoint/time-budget check. Durable trainer state was step 12500,
not the last event step 12565. CPU audit confirmed all model and optimizer
state finite and 100 actual LRs exactly matching warmup/cosine plus saved
multiplier 0.5. Peak configured LR 5e-6, warmup 100, cosine floor 5%, plateau
multiplier reductions, clipping 1, record-weighted accumulation, SOAP/AdamW,
and both checkpoint generations were verified. Dev early stopping and model
EMA are intentionally absent. See `docs/maintenance/PARAKEET_RESUME_AUDIT_20261013.md`.

Reliability changes: save the complete trainer before epoch-boundary full-Train
evaluation; commit resumable loss-pass weighted sums/counts and sampler hash
every 100 batches; enforce evaluation time slicing with cleanup reserve;
handle the final epoch's pending evaluation; skip unnecessary DP backward
calculations during no-gradient loss scoring; allow one train container per app.
Twelve targeted correctness tests passed. Training objective/precision/optimizer
settings are unchanged. Resume replayed from 12500 in new detached L40S app
`ap-YlSK0FZnaLTTmsq6ccTSwo`, call `fc-01M4T46KYY4HJQRP41YA05PYDP`.
Actual logs confirmed ready at 12500 and finite update 12510. Native TDT
gradient relative error 4.6689e-6 passed. Evidence is
`artifacts/parakeet_refinement/resume_verification_20261013.json`.
Do not start another training worker while this app is active. Moonshine and
the separate manually canceled H100 workflow remain stopped. All ordinary
submission packaging must use CPU only.
# Parakeet evaluation cost correction — 2026-10-13

The intermediate full-Train loss scan covered 325,307 recordings / 25,122
microbatches and had reached 231,081 records. It paused all learning while
occupying the GPU. Changed exhaustive evaluation to final epoch only; routine
Train512/heldout200 loss and Dev500 WER/CER still run every 250 updates and
epoch end. Policy provenance is separate from immutable learning config.
CPU audit confirmed finite durable trainer at step12565/epoch2/offset0.
Stopped app ap-YlSK0FZnaLTTmsq6ccTSwo; resumed one L40S in
ap-u3gvc80YISjRfwIT3jJjgD, call fc-01M4TJEDX4GCSRF37A7N9J2NEN.
Actual update12570 observed, 5.756 seconds, loss0.309664, preserved cosine LR.
13 targeted CPU tests passed. Local submission ZIPs remain ready in SUBMISSIONS.md.


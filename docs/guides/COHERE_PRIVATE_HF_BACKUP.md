# Private Cohere checkpoint backup and local packaging

The private repository is
[vanshnawander/cohere-transcribe-sapc2-lora-20261014](https://huggingface.co/vanshnawander/cohere-transcribe-sapc2-lora-20261014).
Uploads run on Modal CPU directly from the training volumes. They neither download
weights to this computer nor interrupt the L40S trainer. The uploader refuses a
public destination and checks repository privacy again after uploading.

The archive contains the complete frozen base model at revision
`d552dadc2922ba6f6c1f994f8db904d52dcaf942`, every available immutable evaluation
adapter, and the recovery generations available when each backup captures the
run. Recovery directories include optimizer and RNG state. Captured generations
are pinned before the trainer can prune them and are retained across uploads.
The trainer keeps two recovery generations, so recovery generations already
pruned before the first backup cannot be recovered. Permanent evaluation
snapshots remain available independently of that retention policy.

`checkpoint_catalog.json` records snapshot steps, source hashes, recovery files,
and aggregate full-Dev metrics. The root adapter follows the best completed
full-Dev epoch by WER, then CER. At the first verified upload this was epoch 2,
step 7,364: **8.4935% WER / 5.7263% CER** on all 47,929 official Dev recordings.
The first archive contained 12 evaluation snapshots through step 9,000 and two
recovery generations. Consult the current catalog for subsequent additions.

The archive also includes aggregate training/evaluation metadata and packaging
source under `packaging/`. Audio, transcript manifests, and per-record predictions
are excluded. After finalization, verified merged models and submission ZIPs are
also archived. `backup_manifest.json` identifies source files by SHA-256 and
size; the uploader verifies the committed remote file sizes and LFS SHA-256 or
Git blob hashes before declaring success. Reports live remotely under
`/runs/hf_backups/cohere_lora_20261014_v1` and locally as metadata only under
`artifacts/cohere_lora/huggingface/`.

Use the `fi-bench` Python environment. To capture an initial backup and then
watch for new immutable snapshots, completed scores, exports, or ZIPs:

```bash
python scripts/submission/modal_ipv4_cli.py run --detach scripts/submission/modal_cohere_hf_backup.py --action backup_watch
```

The CPU watcher polls every five minutes and uploads when these durable artifacts
change. It continues across its time slices and exits after final completion or
a terminal training failure, following a final backup. It checks existing live
watch calls before launching another watcher. A one-time manual upload uses
`--action backup`; inspect status with:

```bash
python scripts/submission/modal_ipv4_cli.py run scripts/submission/modal_cohere_hf_backup.py --action status
```

Do not overlap manual uploads with the active watcher: they share a staging area.
Authentication comes from the locally cached Hugging Face write token, passed as
an ephemeral Modal secret. No token is written into the archive or status reports.

Local checkpoint and ZIP downloads were initially paused at the user's October 15 request.
`artifacts/cohere_lora/local_downloads_paused.json` makes
`watch_cohere_lora_completion.py` exit before any transfer, including during
polling and download retries. The user's subsequent October 15 request to download
and package both best models revoked this pause. The old marker and the new
authorization record are retained under
`artifacts/cohere_lora/packaging_request_20261015/`.

The offline local ZIP builder is ready for use **after a later authorized
download** of a complete merged checkpoint and its actual merged-model full-Dev
result:

```bash
python scripts/submission/package_cohere_local.py \
  --model-dir /path/to/already-local/merged_model \
  --metrics /path/to/merged_full_dev_result.json \
  --output artifacts/cohere_lora/submissions/cohere_track1.zip
```

This command makes no network requests. It requires complete model/tokenizer
assets, fully merged BF16 weights, all 47,929 Dev records, and a metrics weight
hash matching the supplied checkpoint. Adapter-only scores do not satisfy this
check. The ZIP includes `model.py`, executable `setup.sh`, native decoding helper,
provenance, and complete `base_model` assets. Member SHA-256 and CRC checks run
before publication; a companion `.report.json` records the result. The helper
also works beside the mirrored `packaging/templates` directory on Hugging Face.

Synthetic offline tests cover ZIP construction and rejection of incomplete Dev
scores and adapter-only metrics. Actual GPU inference from the extracted ZIP is
validated by the Modal finalizer under the real setup environment before its
submission is marked complete. Preparing the local builder does not imply that
a final five-epoch submission ZIP has already been produced.

The five epochs subsequently completed. Epoch 3 (step 11,044) won both criteria:
8.4033% WER / 5.5940% CER with the unmerged adapter. The actual merged standalone
weights scored 8.4131% WER / 5.6031% CER on the same complete Dev set. Packaging
initially failed because Transformers 5 saved the combined `processor_config.json`
rather than `preprocessor_config.json`. Both supported layouts now pass the
completeness gate; a missing processor configuration still fails. The repair
does not change model weights or training. A detached packaging-only retry uses:

```bash
python scripts/submission/modal_ipv4_cli.py run --detach scripts/training/modal_cohere_lora.py --action finalize
```

This action requires a terminal finalization failure and five completed epochs;
it refuses a live finalizer and does not launch training. After remote completion,
download and independently verify/extract the two runtime-tested ZIPs:

```bash
python scripts/submission/watch_cohere_lora_completion.py
python scripts/submission/finalize_cohere_submissions.py
```

The local finalizer checks full-Dev selection, archive and every member hash,
CRC, executable setup, Python syntax, merged-weight/metric identity, and retained
actual L40S extracted-wrapper checks including a recording longer than 35 seconds.
It publishes `cohere_best_wer_submission.zip` and `cohere_best_cer_submission.zip`
under `artifacts/submission_ready/track1/`, with `cohere_verification.json` and
`COHERE_README.md`. Extracted complete models live under
`trained_models/cohere_transcribe/cohere_lora_20261014_v1/best_wer` and `best_cer`.
Identical extracted files are hard-linked to save disk; selection provenance
remains separate. The two models have identical weights because the same epoch
won both metrics.

The October 15 best-WER and best-CER ZIPs are each 4,133,644,160 bytes and differ
by only 11 bytes of provenance and ZIP metadata. The paired-download workflow
therefore transfers the shared model once. `modal_cohere_zip_delta.py` reads and
hashes both originals on Modal CPU, requires identical model/inference member
hashes, and captures bounded byte differences. `reconstruct_cohere_twin_zip.py`
copies the locally downloaded WER ZIP and applies those metadata differences.
It publishes the CER ZIP only if its complete SHA-256 exactly equals the
independently runtime-tested remote CER archive. Both ZIPs then undergo the
normal local archive/member/extraction checks. This avoids a duplicate 4 GB
weight transfer while preserving the exact two remotely verified archives.

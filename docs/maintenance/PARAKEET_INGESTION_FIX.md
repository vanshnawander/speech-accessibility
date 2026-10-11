# Parakeet Track 1 ingestion dependency repair — 2026-10-06

## Cause

The submitted setup installed PyTorch 2.9.1 into `/opt/sapc_ultra_venv`,
but omitted torchaudio and torchvision. The competition starts ingestion with
the base interpreter. `model.py` prepends the submission's site-packages to its
search path, so importing Transformers could select the base image's torchaudio
alongside the submission's newer PyTorch. The reported undefined C++ symbol in
`libtorchaudio.so` is the resulting binary mismatch.

The previous smoke check ran entirely inside the virtual environment and did
not exercise the interpreter/search-path combination used by ingestion.

## Changes

All three Parakeet Track 1 setup templates now install the matching CUDA 12.8
wheel set together: PyTorch 2.9.1, torchaudio 2.9.1, torchvision 0.24.1.
These versions are listed together in the
[official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).
Setup then imports the submission's `Model` using base `python3`, and verifies
the version and virtual-environment origin of all three libraries. A dependency
leak now fails setup rather than reaching ingestion.

## Packages and checks

- `artifacts/parakeet_ultra_merged_step004600_track1.zip`: rebuilt using the
  existing audited builder. It checks the six-file ZIP layout, CRC, every member's
  SHA-256, model hashes against the merge report, and the report's eight successful
  merged/adapter prediction comparisons. It does not rerun those predictions.
- `artifacts/lora_l40s_b32_parallel_track1.zip`: repaired while preserving its
  seven-file layout. Every base-model and adapter member was hashed before and
  after repackaging and verified unchanged; the two replacement source files were
  checked against the current templates. Archive CRC passed.
- Both ZIPs' `model.py` and `setup.sh` were read back and compared with the source.
- The three setup templates and the container-check script passed `bash -n`.
- The full-step-300 setup template is fixed, but its weights and ZIP are not
  currently available locally; no replacement full-step-300 ZIP was produced.

Current archive checksums are recorded in their adjacent `*_manifest.json` files.

## Competition-image import check

```bash
bash scripts/submission/check_parakeet_ingestion_imports.sh ultra_merged
```

The script uses the amd64 competition image manifest
`xiuwenz2/sapc2-runtime@sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406`.
It installs into a fresh disposable container and captures the base interpreter,
base library versions, and final `SAPC_DEPENDENCY_SMOKE` report in
`artifacts/parakeet_ingestion_fix/ultra_merged_container_smoke.log`.
This import check does not initialize model weights or run GPU inference.

Status: **passed**, container exit status **0**. Base Python
`/opt/conda/bin/python3` imported `Model` successfully. The smoke report recorded
torch `2.9.1+cu128`, torchaudio `2.9.1+cu128`, and torchvision `0.24.1+cu128`,
all under `/opt/sapc_ultra_venv/lib/python3.11/site-packages/`.

The upload copy is
`artifacts/parakeet_ultra_merged_step004600_track1_ingestion_fixed.zip`.
It is a hard link to the rebuilt merged archive, with identical contents and
SHA-256 `74049bb1f4ce33b4e6b3571eb7a1324de4bcac775c8949a771ad845a2505769d`.
The machine-readable result is `artifacts/parakeet_ingestion_fix/verification.json`.
The container import check was run for the merged variant; the LoRA archive
received the dependency repair and integrity checks described above, but was not
separately installed in a fresh container.

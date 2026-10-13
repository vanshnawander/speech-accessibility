# Paused at user request, October 11, 2026, 21:56 IST

**Historical handoff: the user resumed work on October 12.** The pause below
has ended. Moonshine training `ap-wCyWGccnay8Mwmjk5RJBvx` and its WER
watcher `ap-VzUpq3WPwFDrvpUe1Eepzn` were stopped at the user's request on
October 12 at 16:52 IST. **Do not resume Moonshine.** Parakeet FP32
`ap-bWxaT0BwirUCg6WhQNLa2Y` continues. Do not start duplicate workers.

Final Moonshine submission snapshot: `artifacts/moonshine_refinement/submissions/20261012_final/`.
The earlier `20261011_evening/` snapshot has all seven ZIPs saved and verified
locally. The remainder of this document describes the historical October 11 pause.

Do not resume training, packaging, downloads, or verification until the user
asks to resume. Checkpoints and exports remain on Modal volumes.

## Training state

- Moonshine: app `ap-N1fJr8qpL1hs4wRTTTpVne`, optimizer AdamW,
  `/runs/experiments/moonshine_refinement_v1/training/full_fit_v2/adamw`.
  Last earlier durable status showed step 10234, epoch 5. Resume from actual
  `trainer.pt`, not this stale observed step. All model/optimizer/RNG/sampler
  state is saved every 100 updates and evaluation boundaries.
- Parakeet: the original BF16 app `ap-ew11irGUy1ojLb9bS3y6KB` was stopped
  after a same-checkpoint precision diagnostic. Its state was preserved at
  step 1600 and restored into the FP32 continuation. Pause stopped the new app
  `ap-w0B6MuLIfmp9XTfQqRparu`, call `fc-01M4NW1KMEM4EJ7F9MS5MD2BNS`,
  `/runs/experiments/parakeet_ultra_refinement_v1/training/full_fit_fp32_v3/soap`.
  That worker advanced beyond 1600 before pausing. Resume its latest durable
  trainer generation with `precision='fp32'`; preserve all optimizer state.
  See `artifacts/parakeet_refinement/resume-fp32.json` and the guide for evidence.
- Existing `--action launch`/`resume-fp32` guards return old call IDs; they do
  not restart a stopped application. On resuming, add/use an explicit detached
  resume entrypoint for the existing run directory; do not rerun the pilots or
  migrate the old BF16 state again.
- Uncommitted updates may be replayed. No Dev early stopping is configured.
  SOAP is approximate second order, with no demonstrated final advantage over
  AdamW. FP32 reduces measured BF16 amplification but does not remove every
  long-record gradient outlier; clipping and nonfinite checks remain enabled.

## Submission / verification work to resume

- Two frozen remote snapshots are completely packaged and CPU contract-tested:
  `/runs/exports/moonshine_candidates_20261011/` and
  `/runs/exports/moonshine_candidates_20261011_evening/`.
- Local directories: `artifacts/moonshine_refinement/submissions/20261011/`
  and `20261011_evening/`. Their `report.json` records full/member hashes and
  Dev500 metrics. `.pending.zip` files are incomplete downloads and must not
  be submitted. Do not trust file size alone: downloads create sparse files.
- First snapshot has verified local steps 750, 1250, 3250, 3500. The evening
  snapshot has verified local step 1250 and remaining transfers are pending.
  Evening selected steps: 1250, 3250, 6000, 6500, 7000, 7250, 7500.
  Best retained WER is 15.2897% (6000); best CER 10.4874% (7500), on quick
  Dev500 evaluation, not full-Dev CPU streaming or hosted scores.
- Complete CPU dependency wheel cache is exported at
  `/runs/exports/moonshine_cpu_wheelhouse/wheels.zip`; local transfers in
  `artifacts/moonshine_refinement/runtime_wheels/` are incomplete. Its downloaded
  `report.json` contains expected hashes. TLS-preserving process-local IPv4
  CLI helper exists after a storage connection error; neither TLS nor SDK files
  were modified.
- Exact competition Docker setup/testing is unfinished. Test container
  `sapc-moonshine-candidates-20261011` was stopped/removed. Dependencies were
  downloading very slowly. Recreate it from the immutable image digest used by
  `verify_moonshine_candidate_archives.py`. Once the wheel cache is verified,
  the original setup.sh can run with `PIP_NO_INDEX=1` and `PIP_FIND_LINKS` pointing
  to the cache. The setup and inference files themselves remain unchanged.
- Run candidate CPU ingestion and official one-record SCTK checks with
  `scripts/submission/verify_moonshine_candidate_archives.py`, using the Dev CSV
  and a real >2-second 16 kHz mono PCM16 WAV. These are functional checks only.
  No competition_verification.json has been completed for these snapshots.
- Hosted blank scores/getcwd warning remain unconfirmed; user does not currently
  have scoring stdout/output ZIP. Do not claim that hosted scoring is fixed.
- CPU WER-retention watcher `ap-BSvWsHrKt81hj3aAI7ew92` was stopped too; restart
  it only after user resumes. It recovers future qualifying weights without
  changing GPU training, but cannot recover old missing checkpoints.

## Verification already completed

- Five independent Parakeet batching/record weighting/TDT path enumeration and
  finite-difference tests passed after precision support was added.
- Native vs reduced FP32 head-gradient check passed on the resumed worker.
- FP32 production batch smoke restored actual optimizer state and ran four
  updates without OOM; 18.84 GB peak. Fixed 64-record loss improved slightly.
- Both remote Moonshine snapshots passed CPU streaming contract checks for all
  seven complete checkpoints. Download and competition-image checks remain.

Local background jobs and the test Docker container were stopped on pause.
`artifacts/paused_modal_apps_20261011.json` records the shutdown verification.

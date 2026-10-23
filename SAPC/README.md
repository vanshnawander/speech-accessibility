# SAPC: Moonshine Tiny training

A self-contained project for training Moonshine Tiny (27.1M parameters) on SAPC2, and later for distillation.
It lives next to the data, and every path is relative to this folder.

```
SAPC/
  train/  dev/                  raw SAPC2 audio + speaker JSON (unchanged)
  manifests/
    Dev.official.csv            official Dev manifest (ids, normalized refs; sha256 c61a99…)
    train.jsonl  dev.jsonl      built by prepare_data (gitignored)
    report.json                 counts/hours/hashes of the build
  checkpoints/
    moonshine_tiny_step_0008541/  starting point: HF model + tokenizer + trainer.pt (SOAP state)
      history/                    the previous run's config, event log, Dev-1000 scores by step
  configs/
    sft_continue_l4.json        the previous production batch policy (24 GB GPU, e.g. L4)
    sft_continue_6gb.json       same recipe for the local 6 GB GPU (memory-probed)
    smoke.json                  48 records, 4 updates; CPU-friendly end-to-end check
  moonshine/
    prepare_data.py             raw SAPC folders -> manifests
    train.py                    full-weight SFT: SOAP, balanced durations, resume, Dev eval
    evaluate.py                 20 s windowed decoding + quick WER/CER, predictions.csv
    progress.py                 summarize a run: Dev curve, loss trend, ETA
    supervise.py                restart training after crashes until it completes
    losses.py                   low-memory cross-entropy and distillation (KL) losses
    rl.py                       RL on transcription accuracy (sampled transcripts, RLOO, anchors)
    designs.py                  the 15M -> 1M student ladder, exact parameter counts
    student.py                  cut a trained model into a smaller design (Kyutai-style); save/load students
    tokenizer_switch.py         1,024-token byte-level BPE + embedding transplant for sub-10M rungs
  configs/ladder/               one training config per ladder rung, plus the cold-start control
    data.py  text.py  soap.py   batches/sampler, normalization/scoring, optimizer
    normalizer/                 official competition normalizer (copied from SAPC-template)
  runs/                         training/eval outputs (gitignored)
```

## Usage

Everything runs locally on the 6 GB RTX 4050, in the `fi-bench` conda env, from this folder.
All outputs (runs, evaluations, logs, scratch files) stay under `runs/`.

```bash
cd SAPC
conda activate fi-bench

python -m moonshine.prepare_data         # ~5 min; rebuild only if data changes
python -m moonshine.evaluate --checkpoint checkpoints/moonshine_tiny_step_0008541 --limit 1000   # ~10 s on GPU
python -m moonshine.train --config configs/sft_continue_6gb.json --run runs/probe --probe-memory  # peak GPU memory check
python -m moonshine.train --config configs/smoke.json --run runs/smoke                           # 1-minute end-to-end check

# Long run: detached, restarted automatically after crashes, log in runs/logs/:
nohup python -m moonshine.supervise --config configs/sft_continue_6gb.json --run runs/sft_continue_v1 \
    > runs/logs/sft_continue_v1.log 2>&1 &
python -m moonshine.progress --run runs/sft_continue_v1   # Dev curve, loss trend, ETA
kill <python PID of moonshine.supervise>                    # clean stop: checkpoints first, then exits
```

**Every run is resumable.** Rerun the same command and it continues from `<run>/latest.json` with optimizer, data position and random state. The result matches an uninterrupted run up to float32 rounding (max weight difference ~7e-7 on CPU; a new process can add numbers in a different order); `runs/scratch/test_resumable.sh` tests stop, crash, a stale save and config changes, and asserts a 1e-5 tolerance. What guarantees it:

- **Checkpoints:** written every `checkpoint_every` updates and every `checkpoint_every_minutes` (10) minutes, so a crash loses at most a few minutes.
- **Atomic saves:** weights, then optimizer state, then `latest.json`. A crash mid-save leaves the previous checkpoint usable.
- **Clean stop:** SIGTERM or Ctrl-C finishes the current update, saves, then exits.
- **Supervisor:** `moonshine.supervise` restarts after a crash or out-of-memory error. It gives up after 3 crashes in a row without progress.
- **Recipe lock:** only the recipe is locked. Logging, eval and checkpoint cadence, and thread counts may change between restarts. A changed Train manifest is refused.
- **Time budget:** `--max-hours N` checkpoints and exits cleanly after N hours.

**Signals:** send them to the real `python` process (or use `conda activate`), not to a `conda run` wrapper. `conda run` exits without waiting for the checkpoint.

**ETA:** every logged update includes `seconds_per_update`, `eta_epoch`, `eta_run` and `eta_finish_utc`. They're measured from wall-clock time, so Dev evals and saves are included. `progress` prints them.

- **Outputs:**
  - `events.jsonl`: per-update loss, LR, gradient norm and ETA, plus every Dev eval.
  - `checkpoints/`: the last 2 resumable states.
  - `best/`: the best Dev-1000 WER model, in plain HF format.
  - `evaluations/<tag>/predictions.csv`
- **Step numbers** in a new run start at 0. The init checkpoint was step 8541 of the previous run.
- **Official numbers:** score `predictions.csv` with `SAPC-template/evaluate.sh` (SCTK). The quick scorer reads 18.97% WER on archived step-8000 predictions where SCTK reported 18.92%.
- **6 GB config:** 8 microbatches of up to 192 recordings / 1152 padded seconds per update. The heaviest batches peak at 4.0 GB.

## Modal (L40S) runs

`modal_runs/app.py` runs the same `moonshine` package on Modal. Its docstring lists the commands.

- **Data on Modal:** the full official Train set (336,071 recordings, 875 speakers, 742.7 h), versus 297,781 locally.
- **Remote folder:** everything is written under `/runs/sapc_moonshine/` on the `sapc2-training-runs` volume.
- **Download:** `modal run modal_runs/app.py::download --run <name>` copies logs, evaluations and `best/` into `runs/from_modal/<name>/`.
- **Budget:** `--max-hours` is enforced across retries via the run's `budget.json`.
- **Before a long run:** run `::benchmark`, which reports throughput, GPU utilization and data wait per batch policy, and `::probe`, which reports peak memory on the heaviest batches.
- **Memory headroom:** usable memory differs between L40S containers (44.4 vs 47.7 GB seen), so keep at least about 30% headroom.

L40S measurements for m15 with the Tiny teacher (`runs/from_modal/benchmark_*.json`):

| Setting | Audio h per GPU h | GPU util | Peak | Notes |
|---|---|---|---|---|
| 768 x 2, checkpointing | 549 | 84% | 18 GB (probe 15 GB) | **used** |
| 768 x 2, no checkpointing | 644 | 83% | 43 GB | OOM on a 44 GB container |
| 1536 x 1, checkpointing | 490 | 86% | 25 GB | |
| 384 x 4 | 429–477 | 65–79% | | GPU underused |

Data wait was 0% in every setting, so audio loading is not the bottleneck.

## Model families and the Cohere runs

`moonshine/families.py` puts Moonshine and Cohere Transcribe (~2B) behind one interface (load,
processor, batch, decoder prompt, Dev transcription); `config["family"]: "cohere"` selects it.
RL (`moonshine/rl.py`) runs the audio encoder once per recording and decoder-only passes for the
k samples, the reference and the anchor. Cohere's BatchNorm is kept in eval mode permanently
(`model.train()` would otherwise re-enable batch statistics; that bug produced a drifting KL).

Modal tooling (all in `modal_runs/`):

| command | purpose |
|---|---|
| `python launch.py --config C --run R --max-hours H --gpu h100` | start/resume a run server-side on the deployed app (survives local disconnects) |
| `python watch.py --run R` | monitor: every Dev eval, periodic summaries, anomaly warnings, stall detection |
| `modal run app.py::benchmark --config C --gpu h100` | throughput, GPU utilization and data wait per batch policy |
| `modal run app.py::probe --config C --gpu h100` | peak memory on the heaviest batches |
| `modal run app.py::evaluate --family cohere --checkpoint P --name N --beams 4` | stand-alone Dev evaluation (bf16 inference) |
| `python publish.py --modal-run R --repo user/name ...` | publish a run's best model to a public HF repo with its Dev table |
| `python ladder_pipeline.py` | the small-model chain m7g → m1s, one rung at a time |

Published models (all public, each card lists every Dev-1000 evaluation of its run):
`vanshnawander/sapc2-moonshine-tiny-rl`, `sapc2-moonshine-m24`, `sapc2-moonshine-m15s`, `sapc2-moonshine-m10s`,
`sapc2-moonshine-m7g`, `sapc2-moonshine-m5g`, `sapc2-moonshine-m3g`, `sapc2-moonshine-m2s`,
`sapc2-cohere-transcribe-sft` (step 1000: 7.58% Dev-1000, **8.33% / 5.60% full Dev** at beam 4; the submitted
Track 1 model) and `sapc2-cohere-transcribe-sft-v1` (step 1200 of the continued SFT: 7.37% Dev-1000 but 8.40% /
5.65% full Dev, i.e. the subset gain did not transfer). Error analysis: `python -m moonshine.analyze`,
reports under `runs/analysis/` (summary in `runs/analysis/REPORT.md`).

Final Cohere outcome (2026-10-23): full-weight SOAP SFT (v1 at 5e-6, v2 at 2e-6) and four RL configurations
(v2 hard set / summed log-prob, v3 balanced / mean, v4 signal-only from the step-1200 model) all left full-Dev
WER within 0.1 points of the step-1000 checkpoint; beams 4/8 give 7.33% / 7.57% on Dev-1000 (greedy 7.35%).
The small-model ladder ended at m2s (2.03M, 88.47% Dev-1000); the pipeline's 80% guard stopped it there, so
m1s was not trained.

## Submission packages

| track | script | package | contents |
|---|---|---|---|
| 1 (GPU, whole recordings) | `submission/build_cohere_track1.py` | `runs/submissions/cohere_step1000/submission_beam4.zip` | `model.py`, `setup.sh`, `decoding.json`, `base_model/` (BF16, 4.1 GB) |
| 2 (CPU streaming) | `submission/build_tiny_track2.py` | `runs/submissions/tiny_rl_step4446/submission_beam{1,4}.zip` | ONNX Tiny, `model.py`, `setup.sh` |

The Track 1 wrapper (`submission/cohere_track1/model.py`) decodes exactly as the Dev scores were measured:
BF16, Cohere's native 35 s chunking for long audio, generation cap 32 + 12 tokens/s, beam width from
`decoding.json`. The build converts the FP32 checkpoint to BF16, checks the packaged `Model.predict` against the
saved Dev-1000 predictions, and zips.

See [PLAN.md](PLAN.md) for the road to lower WER: teacher, Kyutai-style distillation, RL, CPU latency.

## Starting point: step 8541

Previous recipe: SFT from the epoch-5 Moonshine Tiny parent, using one-sided 64-row blocked SOAP, FP32 weights with BF16 autocast, peak LR 1e-5 with cosine decay, and equal draws over 8 duration buckets. It was stopped at balanced epoch 2, update 1600/6549.

Dev-1000 WER by step, all on the same hashed subset (SCTK unless noted):

| step | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 | 8000 | 8541 (quick, local) |
|---|---|---|---|---|---|---|---|---|---|
| WER % | 19.43 | 19.39 | 18.65 | 18.77 | 18.76 | 19.05 | 18.42 | 18.92 | **18.86** |
| CER % | 13.79 | 13.64 | 12.61 | 13.16 | 13.09 | 13.30 | 12.60 | 12.87 | **12.86** |

Dev-1000 has been flat at about 18.4–19.4% since step 1000. More of the same SFT is unlikely to help much by itself.

`sft_continue_*` keeps the weights and SOAP moments and starts a fresh cosine at 7e-6, about where the old LR schedule had reached.

## Differences from the previous (Modal) setup

- **Local Train is a subset.** `train/` has 775 of the 875 official Train speakers: 297,781 of 336,075 records, or 653.6 h. Dev is complete (124 speakers, 47,929 records).
- **The cursor can't be replayed.** The old data cursor applied to the full 336k list, so this is a warm start (weights + optimizer), not an exact continuation of epoch 2.
- **Targets are the same.** The recipe is cleaned raw cased/punctuated text, falling back to normalized text. That covered 296,377 records with clean raw text and 1,408 with the fallback.

## Not carried over (in the main repo if needed)

| What | Where |
|---|---|
| Sequence RL phase (RLOO/REINFORCE + CE anchor), planned after SFT | `scripts/training/asr_balanced_rl.py` (`fast_update`) |
| Modal launcher / images | `scripts/training/modal_asr_balanced.py`, `modal_moonshine_tiny.py` |
| ONNX export + CPU Track-2 streaming wrapper | `scripts/training/moonshine_tiny_worker.py` (`export_onnx`), `artifacts/moonshine_tiny_balanced_20261021_step_0008541/inference_source/` |
| Earlier distillation attempts (Cohere teacher pseudo-labels) | `scripts/training/moonshine_tiny_distill_worker.py`, `cohere_tiny_teacher_worker.py` |
| Full recovery bundle with checksums | `artifacts/moonshine_tiny_balanced_20261021_step_0008541/` |

# Small streaming ASR pilots (SAPC2 Track 2 direction)

Pilot experiments run on IIIT Ada through the orchestrator's server broker. They ask how to make a **trained streaming model** small and low-latency for dysarthric speech, and whether training on dysarthric speech transfers to typical speech.

## Why this direction

Earlier project results (see `SAPC/PLAN.md`, `docs/guides/CTC_TRAINING_STATUS.md`):

| Model | Params | Dev WER | Truly streaming? |
|---|---|---|---|
| Moonshine Tiny, SFT + SOAP + RL, beam 4 | 27.1M | 16.7% | No: re-decodes a growing window every 2 s |
| Moonshine students cut from Tiny | 2–24M | 22–88% | No |
| Compact CTC from scratch | 1–6M | 60–97% | Yes |
| Adapted streaming FastConformer-CTC, INT8 CPU | 26.5M | 27.4% | Yes, 80 ms chunks, cached state |

Small models trained cold failed. Small decoders cause insertions and run-on output. The open question is how to shrink a *trained* streaming encoder, and how little context and lookahead it needs.

## Pilots

| ID | Question | Training | Script |
|---|---|---|---|
| P0 | How much left context and lookahead does a streaming encoder need on dysarthric speech, and is RNN-T worth it over CTC? | None (zero-shot) | `pilots/p0_context_sweep.py` |
| P1 | Does short adaptation recover accuracy at short windows and low lookahead? CTC-only versus hybrid loss, single versus multi-lookahead. | ~1 GPU-hour per arm | `pilots/p1_adapt.py` |
| P2 | Transfer: does dysarthric training generalize to typical speech, relative to typical-speech training? | Scores P1 models | `pilots/p2_eval_sets.py` |
| P3 (planned) | Reference/memory-token attention: a few summary tokens carry long context, plus a short local window, at constant cost per chunk | Depends on P0/P1 | — |
| P4 (planned) | Depth and width cuts of the adapted encoder with distillation from it, versus a cold start at the same shape | Depends on P1 | — |

### P2 transfer design (matched hours)

Each arm uses the same starting model, recipe, steps and streaming setting; only the 100 training hours differ:

| Arm | Training data |
|---|---|
| Base | None (pretrained streaming FastConformer) |
| SAPC-100 | 100 h SAPC2 Train, all 775 speakers (`data/train_100h.jsonl`) |
| Libri-100 | LibriSpeech train-clean-100 (`data/libri_train_clean_100.jsonl`) |
| Mix-100 | 50 h of each |

Test sets:
- SAPC Dev-1000
- LibriSpeech test-clean / test-other
- Typical-speech sets from the Open ASR Leaderboard mirror: VoxPopuli (accented), AMI-cleaned (meetings), Earnings-22 (accented, domain-specific), Common Voice (crowd-sourced)

GigaSpeech and SPGISpeech are excluded because their sources require accepting usage terms. TED-LIUM is not in the mirror.

Caveat: NVIDIA's base model was pretrained on a large English mix that includes LibriSpeech. So typical speech is in-domain for the starting point, and Libri-100 controls for "any fine-tuning". The measured quantities are:
1. How much typical-speech accuracy each arm keeps or loses.
2. Whether SAPC training helps the hardest typical sets (accented, spontaneous) more than Libri training does.

## Running

Everything runs from the Ada workdir (`/home2/vansh.nawander/sapc-streaming`). Commands go through `orchestrator/server_inventory.py` (`push`, `push-tar`, `run`) in the autonomus-agent repo:

```bash
sbatch slurm/setup_env.sbatch                      # CPU-only: .venv with torch 2.6/cu124 + NeMo
sbatch slurm/fetch_data.sbatch                     # CPU-only: LibriSpeech + ESB test sets
sbatch slurm/pilot.sbatch p0_context_sweep         # GPU
sbatch slurm/pilot.sbatch p1_adapt --save-model   # defaults to train_100h_flac.jsonl; --mix "train_all_flac.jsonl:200,libri_train_clean_100.jsonl:100" for mixes
sbatch slurm/pilot.sbatch p2_eval_sets --model results/p1_<job>/model.nemo --tag sapc100
```

Data layout:
- SAPC Train lives on Ada as tar shards (`data/shards/*.tar`). Each GPU job unpacks them, and the LibriSpeech training archive, onto node-local disk (`slurm/common.sh: stage_train`), then removes that private copy when it ends.
- Evaluation sets are read from `data/` directly.

Metrics use the vendored SAPC normalizer and quick scorer (`sapc_text/`, copied from `SAPC/moonshine/text.py`). It is within about 0.05 WER points of official SCTK, so numbers compare with earlier Dev-1000 results. Dev-1000 is the same first-1,000-by-SHA-256 subset used before.

## Storage note

Your `/share1` quota on Ada is exhausted at about 0.5 GB, so the project lives on `/home2` (50 GB quota). The full 72 GB SAPC Train set needs a larger quota from the Ada admins. The pilots use the 100-hour subset (11.5 GB).

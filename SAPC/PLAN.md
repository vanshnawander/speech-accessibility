# Plan: Moonshine Tiny below 10% WER

Goal: push Moonshine Tiny (27.1M) from about 18.8% Dev WER toward 10% or lower, using
distillation, teacher forcing, and RL. Then make it fast on CPU, with the first stable word
as early as possible (target 200 ms).

All experiments run locally on a 6 GB RTX 4050 (conda env `fi-bench`), from this folder.

## Where we stand (Dev WER / CER)

| Model | Params | Same tokenizer as Tiny? | Dev WER | CER | Notes |
|---|---|---|---|---|---|
| Cohere Transcribe + LoRA (epoch 3, merged) | ~2B | no | **8.41%** | 5.60% | full Dev, SCTK. Best model we have |
| Parakeet refinement | 0.6B | no | 13.12% | 8.99% | full Dev |
| Moonshine Streaming Medium | ~245M | no (same IDs, different vocab file) | 17.88% | 12.49% | full Dev |
| **Moonshine Tiny, step 8541** | 27.1M | — | **18.75%** | 12.83% | Dev-1000, quick scorer, GPU |
| Moonshine Base (not fine-tuned yet) | 61M | **yes, identical** | ? | | 8+8 layers, width 416 |
| Compact CTC trained from scratch | 1–5M | no | 53–68% | | failed |

Two observations shape the plan:

1. Tiny's supervised training has plateaued: Dev-1000 stayed at 18.4–19.4% from update 1k to 8.5k.
   More of the same won't reach 10%.
2. The from-scratch 1–5M models failed. Kyutai's post saw the same thing: models trained cold at
   the final size "stay near" a much worse quality. Small models have to be cut down from
   trained bigger ones and distilled.

## The Kyutai recipe and how it maps to ASR

Source: "The tiny TTS was actually 10x too big" (kyutai.org/blog/2026-10-20-pocket-tts-small).
They shrank a 300M TTS to 18.2M with no quality loss, and down to 1.9M.

| Kyutai (TTS) | Our version (ASR) |
|---|---|
| Strong 300M teacher of the **same architecture** | Fine-tuned **Moonshine Base** (61M): same architecture and tokenizer as Tiny. Cohere (8.4%) teaches Base. |
| Make the teacher **easy to distill**: project the 1024-d backbone output to its top 64 principal components, fold the projection in, briefly fine-tune the teacher | Give the Base teacher a 288-d bottleneck (PCA) on what the encoder hands the decoder, so a Tiny-width student can match it exactly. Briefly fine-tune Base with it. |
| **Bake inference tricks into the target** (classifier-free guidance, which costs 2 passes, is distilled into 1 pass) | Distill the teacher's **beam-search** output and its token distributions, so greedy Tiny gets beam quality. Cohere's text (from a ~2B model) can be baked in the same way. |
| **Gradual structured pruning + distillation to convergence after every cut**; never start cold | Base 8 layers → 6 (keep bottom and top layers), width 416 → 352 → 288 (rotate the residual stream onto its principal components and keep the largest), keep the attention heads and FFN units with the largest weights. Distill to convergence after each cut. Compare against distilling straight into the existing Tiny weights. |
| Low-rank text table (rank 64) | The 32,768 x 288 embedding/output table is 9.4M of Tiny's 27M parameters. Factorize it later for size and CPU speed. |
| **Reward fine-tuning** with the distillation loss kept as an anchor (3k steps) | RL on sequence WER (RLOO / REINFORCE, already written in the main repo) with KD + CE anchors. |
| Shrink every part separately | Encoder and decoder can be cut separately; the decoder runs once per token on CPU, so its size matters most for speed. |

## Stages and milestones

Each stage is accepted only if Dev-1000 improves, as the `progress` tool shows. Full-Dev SCTK
numbers come at the end of each stage.

**Stage 0: baseline and infrastructure** (done / running)
- Clean, readable training code; manifests; quick scorer within 0.05 points of SCTK.
- Exact resume; 6 GB memory probe (peak 4.0 GB on the heaviest batches).
- Running: `runs/sft_continue_v1`, a plain SFT continuation that shows the SFT ceiling on this data.

**Stage 1: a good teacher.** Target: Moonshine Base at 12% WER or lower on Dev-1000.
1. Full fine-tune of Moonshine Base on Train (same trainer, new config). Fits 6 GB: 61M params plus SOAP state.
2. Teach Base with Cohere: decode Train with Cohere (beam) and use its output as extra or
   alternative targets where it agrees with the reference; keep the human labels as the anchor.
   Cohere doesn't fit 6 GB for decoding at full speed, so plan to run this one-time job in
   chunks with `--max-hours`.
3. Add augmentation (speed perturbation, SpecAugment). Current training uses none.

**Stage 2: distill into Tiny.** Target: Tiny at 14% or lower.
1. Token-level KD: KL(teacher ‖ student) on teacher-forced token distributions plus CE on the
   labels. Possible because the tokenizers are identical.
2. Sequence-level KD on the teacher's beam outputs.
3. Kyutai-style cut path from Base, compared against distilling into the existing Tiny.
4. Optional hidden-state matching through the 288-d bottleneck.

**Stage 3: RL.** Target: Tiny at 12% or lower, pushing toward 10%.
- Sequence reward = −(substitutions + deletions + insertions), min over the two refs; KD and CE anchors; short-clip RLOO.

**Results so far (Modal L40S, full Train set, Dev-1000 quick WER, 1 epoch = 1,332 updates):**

| Model | Params | What changed | Step 300 | Step 900 | Best |
|---|---|---|---|---|---|
| m15 | 15.1M | decoder 6→4, FFN, rank-64 vocab, **all at once** | 62.4% | 46.6% | 38.4% (2 epochs) |
| m24 | 23.8M | decoder 6→4 **only** | 27.9% | 22.9% | **22.1%** (1 epoch) |
| m15s | 14.6M | m24 + vocabulary switch to 1,024 BPE | 49.7% | running | |

Final ladder (Modal L40S, best Dev-1000 quick WER): m24 22.06%, m15s2 31.88%, m10s 40.50%, m7g 52.68%,
m5g 62.83%, m3g 69.04%, m2s (2.03M) 88.47%. The pipeline stops when a rung ends above 80%, so m1s was not
trained from m2s. No rung below Tiny met the 20% target; see the paper's Appendix D for the diagnosis
(insertions/run-on from small decoders, each width cut costing 10–12 points at this budget).

Lesson, matching Kyutai: cut one thing at a time. Body cuts recover fast. Factorizing the 32k
vocabulary was the main damage, so the small models now use the 1,024-token tokenizer
(m15s → m10s → m5s, with exact token distillation below m15s) instead of the rank-64 table.

**Stage 3b: the student ladder, 15M down to 1M.** Target: every rung under 20% Dev WER.

Shapes and exact parameter counts: `python -m moonshine.designs`. Cut tool: `moonshine/student.py`.
Configs: `configs/ladder/*.json`. Inspired by Kyutai (gradual cuts, distill to convergence after
each cut, low-rank text table) and Indra OCR (tiny depthwise/pointwise CTC recognizers).

| Rung | Params | Shape (width, heads x 36, enc+dec layers, FFN) | Vocabulary | Cut from | Teacher |
|---|---|---|---|---|---|
| m15 | 15.1M | 288, 8, 6+4, 960 | 32,768 at rank 64 | Tiny | Tiny (later: Base) |
| m10 | 10.1M | 240, 6, 5+4, 768 | 32,768 at rank 64 | m15 | Tiny (later: Base) |
| m10v | 8.2M | same as m10 | **1,024** (byte-level BPE) | m10 | none: CE on human labels |
| m5 | 4.6M | 192, 5, 5+3, 576 | 1,024 | m10v | m10v |
| m2 | 2.0M | 144, 4, 4+2, 384 | 1,024 | m5 | m10v |
| m1 | 1.2M | 112, 3, 4+2, 256 | 1,024 | m2 | m10v |

Recipe per rung: cut from the previous *trained* rung (importance measured on real Train
audio), then train with 0.5 x CE + 0.5 x KL(teacher ‖ student), SOAP, peak LR 3e-5 (5e-5 for
the smallest), Dev-1000 every 250 updates. Move to the next rung only once Dev-1000 stops
improving for 3 evaluations. Finish released rungs with a short RL phase (rl.py).

Why these choices:
- **The vocabulary switch is its own rung.** Even rank 64, the 32k table costs 2.1M, too much
  below 10M. Changing vocabulary breaks token-level distillation, so it happens once, on an
  unchanged body (m10 → m10v), with embeddings transplanted from the old vocabulary.
  Below that, all rungs share the 1,024-token tokenizer, so exact distillation works again.
  Byte-level BPE can still spell words never seen in Train (5% of Dev tokens).
- **No pseudo-label targets on Train.** Kyutai bakes teacher outputs into targets because TTS has
  no single right answer. Our human transcripts are correct prompts, and teacher transcripts
  would be worse. Teacher labels are only for extra *unlabelled* audio (see data below).
- **Model limitations found:** transformers' Moonshine can't do grouped-query attention (query
  reshaped with the KV-head count), and encoder and decoder share one FFN size. Designs avoid both.
- **Head size stays 36** on every rung (rotary embeddings); width shrinks by dropping heads.

Verification built into the plan:
- **Cold start (Kyutai's key ablation):** `configs/ladder/m5_cold_start.json` trains the m5
  shape from random weights with the identical recipe and teacher. If the cut model isn't
  clearly better at equal steps, the cut path is broken.
- **Raw-cut damage:** each cut is scored on Dev before retraining (`cut_report.json` + evaluate).
  The identity cut reproduces Tiny exactly (tested).
- **Gradual vs. one-shot:** if time allows, cut m1 directly from m10v and compare with the
  m10v → m5 → m2 → m1 path.

Compute on the 6 GB GPU: Tiny runs about 11 s per update, about 6 h per balanced epoch. Smaller rungs
are faster, but with a teacher forward pass per update the whole ladder is several days of GPU
time. Rungs run one at a time; the SFT baseline run must finish or be stopped first.

**Extra audio data: not needed yet.** Distillation only needs audio (the teacher provides the
targets), so more audio can help small students if they *overfit*, i.e. train loss far below
Dev loss. Decide after m5: if m5 overfits, add clean read speech (e.g. LibriSpeech
train-clean-100, about 6 GB) labelled by the teacher. If it underfits (both losses high), more
data won't help; capacity or the recipe is the problem. Disk has 53 GB free.

**Stage 3c: Cohere Transcribe toward <4% Dev WER (added 2026-10-23).**

Start: `asr_balanced_fast_rl_20261021_v2/cohere/snapshots/step_0001000` (7.58% Dev-1000 SCTK; beams 4/8 give
7.44/7.42%, so decoding is not the lever). Two runs in parallel on H100s (chosen by measured
throughput per dollar: 38.7k recordings/$ at 48 recordings per microbatch, still rising; the
A100-80GB could not match it):
1. `cohere_rl_v2`: RLOO (k=4, summed log-prob, KL 0.02 to the frozen start, CE anchor 0.1) on
   the 47,626-recording set of Train recordings Cohere got wrong plus as many it got right;
   192 recordings per update, encoder once per recording; 3 epochs, LR 5e-7. Dev-1000 every 100 updates.
2. `cohere_sft_v1`: one full duration-balanced SFT epoch (repeat cap 2) at LR 5e-6, 256 per update.
Status 2026-10-23 10:45 UTC: RL v2 (hard set, summed log-prob, 5e-7) degraded Dev to 9.05/8.12%;
RL v3 (full Train, mean log-prob, 2e-7) had no trend over 400 updates; both stopped. SFT v1 (5e-6)
flat at 7.79–7.81% through step 800; SFT v2 (2e-6) running beside it. 11:45 UTC: SFT v1 best 7.37% (step 1200), running to its cap; SFT v2 (2e-6) stopped at step
1200 (best 7.50%); RL v4 launched from the frozen SFT v1 step-1200 checkpoint (1.6 h cap).
Final: Dev-1000 at beams 1/4/8, full Dev at beam 4 and 8. Everything published to HF with the
Dev tables (`modal_runs/publish.py`).
**Outcome (2026-10-23 19:30 UTC):** SFT v1 completed its epoch (3,852 updates; best Dev-1000 7.37% at step 1200,
final 7.60%). RL v4 from the step-1200 model: 7.37 → 7.49/7.46/7.41/7.37/7.48%, stopped at 525. Stand-alone
re-evaluation of step 1200: Dev-1000 greedy 7.35%, beam 4 7.33%, beam 8 7.57%; **full Dev beam 4 8.40% / 5.65%,
worse than the step-1000 checkpoint's 8.33% / 5.60%**. The subset gain was selection noise; the step-1000
checkpoint is the submitted model. Full-Dev beam 8 was skipped (beam 8 is worse on Dev-1000 and costs ~$3).
Conclusion: on this model, more supervised training, beams and sequence RL are all within ±0.1 points on full
Dev; <4% is out of reach with these means (the hard-speaker analysis above says why).

Honest ceiling check: the worst 10% of speakers carry 30% of Cohere's errors at 55–83% WER with
confident references and no `UNK`; getting below 4% means recognizing those speakers, which no
model has done so far. 4% is the target; 6% would already be a strong result for the paper.

Budget (Modal, $100 cap): about $51 before 2026-10-23; benchmarks/probes/false starts ~$5; m7g
~$3; RL v2 at most $12 (3 h cap); SFT v1 at most $10; evals ~$2. Remaining ladder rungs ~$10.


**Stage 3d: Granite Speech 5.0 2B vs Cohere (added 2026-10-23 evening).**

Question: does IBM's `granite-speech-5.0-2b` (conformer CTC encoder + Q-Former + Granite 4.0 1B LLM, 2.3B
parameters) match Cohere Transcribe on SAPC2 zero-shot and after one epoch of the same full-weight SOAP SFT?
Family: `moonshine/families.py::GraniteFamily` (chat prompt `USER: <|audio|>{task}\n ASSISTANT:`, loss on the
transcript tokens only, whole recordings, vocab 100,353). Prompt chosen by measuring the model card's four
ASR prompts on Dev-1000: raw transcript prompt 20.25% beat punctuation 20.92% and the language-ID variants.

Zero-shot (quick scorer, greedy): Dev-1000 Granite 20.25/13.84 vs Cohere base 17.55/11.87; full Dev Granite
22.12/15.22 vs Cohere 18.91/12.88 (official SCTK for Cohere: 18.86/12.84).

Training (`modal_runs/configs/granite_sft_e1.json`, run `granite_sft_e1`, H100): one plain epoch (1,841 updates
of up to 256 recordings), peak LR 1e-5, 200 warmup, cosine to 10%, Dev-1000 every 250 updates. Efficiency
work before the final launch: the first run peaked at 78 GB and ran 11-12 s/update at 45-60% GPU; profiling
showed 6.4 s CPU vs 4.8 s GPU per update with 236 forced syncs and repeated FP32->BF16 weight casts.
Fixes: activation checkpointing on the conformer blocks (peak 47 GB), one autocast cast cache per update,
no per-microbatch `.item()`/isfinite syncs. Result: 10.3 -> 6.4 s/update in the benchmark, 7.2 s/update
live (70% GPU; the rest is kernel-launch overhead of 136k launches per update, which only
torch.compile/CUDA graphs would remove). A run started on a stale warm container had to be relaunched;
runs now log `code_sha256` in their start event. Comparison write-up: `runs/analysis/GRANITE_VS_COHERE.md`.

**Direction change (2026-10-25): local small models only.** All training from now on is Moonshine
Tiny and the ladder students on the local 6 GB GPU; no further Modal training. The Granite one-epoch
run stays paused at step 752 (best Dev-1000 10.74% at step 500, exported on the volume) and is not
resumed unless asked.

**Stage 3e: the softmax/cross-entropy fix (arXiv 2610.31642).** Barron et al. show that standard
cross-entropy zeroes the target gradient once the logit margin passes the FP32 precision cliff
(~16.6) while the other gradients stay positive, and that soft-target distillation keeps a spurious
gradient when student and teacher agree. Both reproduced; log-space forms added to `moonshine/losses.py`
behind the recipe key `stable_losses` (SFT, KD and RL), verified by FP64 gradcheck and an exact
reference (`runs/scratch/softmax_fix_check.py`). Measured on Train batches: 0.43% of Tiny's target
tokens (mostly EOS) are past the cliff and the parameter gradient differs by 0.7%; the m7g student
never reaches it. A deterministic two-arm A/B on Tiny (`configs/ab_tiny_softmax_*.json`,
`runs/ab_tiny_softmax/`) showed no gain: at update 100 the stable arm is 0.22 points worse on
Dev-1000 (16.76% vs 16.54%, both drifting up from 16.20% under plain CE), so the flag stays opt-in
(default false) and is not claimed as an improvement. Write-up:
`runs/analysis/softmax_fix/SOFTMAX_FIX.md`.

**Stage 3f: the ladder on full Dev, locally (2026-10-26/27).** Every student is now scored on all 47,929 Dev
recordings on the local GPU (greedy; beam 4 and the local second epochs follow in the same queue):
m24 23.76%, m15s2 33.84%, m10s 43.60%, m7g 54.55%, m5g 64.55%, m3g 71.13%, m2s 88.4% WER, each 1-3 points
above its Dev-1000 score. Error analysis per model and across models (duration, etiology, failure modes,
hardest recordings): `runs/analysis/ladder_full_dev/` with the paper-facing summary `LADDER_FULL_DEV.md`.
Cards on Hugging Face carry the full-Dev section and the prediction files (`evaluations/`). The whole
pipeline is a resumable sequential job queue: `runs/queue/make_ladder_queue.py` -> `ladder.json`,
run by `runs/queue/run_queue.py` (log `runs/logs/ladder_queue.log`); the undertrained students
(m7g, m5g, m3g, m10s) get a local second epoch (`configs/ladder_local/*_e2.json`, runs in
`runs/ladder_local/`), each followed by its own full-Dev evaluation and a publish-if-better step.
Local evaluation needs `--max-padded-seconds 200`: two padded 200 s windows in one batch make SDPA
fall back to the math kernel and exceed 6 GB.

**Stage 3g: Track 2 round on Modal (2026-10-27, $30 allowance, about $25 spent).** Tiny RL v2 (summed
log-probs) is not an improvement: its best checkpoint equals RL v1 on full Dev (18.63/16.70 vs 18.62/16.72) and
900 further updates stayed flat, so the Track 2 submission stays `runs/submissions/tiny_rl_step4446/submission_beam4.zip`
(official-style latency on 100 Dev recordings: TTFT identical to greedy, TTLT median 201 ms vs 148 ms, p90 455 vs 311).
The students gained from a further SOAP epoch plus RLOO (4 samples, summed log-probs, no activation checkpointing
on the Modal image): m24 23.76 -> 21.87 greedy / 21.05 -> 19.74 beam 4 (Dev-1000 22.06 -> 19.61); m15s2 33.84 -> 31.64
greedy / 30.18 -> 28.37 beam 4 (Dev-1000 31.88 -> 29.29). Both are published (`sapc2-moonshine-m24`, `-m15s`) and
packaged for CPU streaming (`runs/submissions/{m24_rl2,m15s2_rl2}_track2/submission_beam4.zip`, 40/40 ONNX parity).
Generated status document: `runs/analysis/track2_models/track2_models.pdf` (`make_track2_models.py`).

**Stage 4: CPU speed and stable TTFT.**
- Stable TTFT = time from speech onset until the first emitted word already equals the final
  first word. The best package so far had a median of 698 ms (5M CTC). The old Tiny wrapper only
  emits every 2 s.
- Levers:
  - emit partials every 80–160 ms;
  - re-encode only a short growing window, plus caching;
  - ONNX with tuned threads; INT8 only if accuracy holds (naive INT8 broke Tiny before);
  - smaller decoder, low-rank vocabulary;
  - "local agreement" rule: publish a word once two consecutive partials agree.
- Honest limit: a word can't be recognized before enough of it has been spoken. With slow
  dysarthric speech, 200 ms from onset may be unreachable for many utterances. We measure the
  distribution and minimize it rather than promise the number.

## Is 10% realistic?

Unknown. The only model under 10% is Cohere at ~2B parameters, 75x Tiny's size. Kyutai's
18M student matched its 300M teacher, but TTS tolerates small errors better than ASR, where every
word counts. Treat 10% as the target, and 12–14% as a strong intermediate result that would
already be a large gain over 18.8%.

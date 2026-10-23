# Balanced ASR continuation and faster sequence RL

Approved 21 October 2026. All GPU work and source audio stay on Modal.
Run root: `/runs/experiments/asr_balanced_fast_rl_20261021_v2`.

The original epoch-3 Cohere failure analysis describes the parent model. Its
word-error counts and duration frequencies do not establish that frequency caused
its WER pattern. This experiment tests a concrete balanced sampling intervention.
Official Dev manifests and metrics remain unchanged.

## Approved eight-bucket sampler

| Duration seconds | Unique Train recordings | Draws per balanced epoch | Share |
| --- | ---: | ---: | ---: |
| ≤2 | 6,674 | 103,660 | 12.5% |
| 2–3 | 30,411 | 103,660 | 12.5% |
| 3–5 | 103,660 | 103,660 | 12.5% |
| 5–8 | 102,072 | 103,660 | 12.5% |
| 8–12 | 49,021 | 103,660 | 12.5% |
| 12–20 | 26,052 | 103,660 | 12.5% |
| 20–35 | 11,608 | 103,660 | 12.5% |
| >35 | 6,577 | 103,660 | 12.5% |

Each balanced epoch has 829,280 draws, retaining all 336,075 original Train IDs.
Repeat each bucket in independently shuffled complete cycles, then a shuffled
partial cycle; repetitions per record differ by at most one within its bucket.
Merge sparse tails as explicitly approved; no individual 0–1s or 120+s bucket is
independently repeated to 103,660. Balance is by recording exposure, not audio
hours, tokens, or GPU time. Repeating long recordings increases work. The seeded
virtual draw list is reshuffled by the established duration packing sampler;
complete waveforms and transcripts stay intact.

Cohere starts from the last valid full-weight SOAP recovery at step 100. Tiny
starts at step 400. The old runs are stopped at committed boundaries and retained.
The new bootstrap records source run, cursor, epoch, model/trainer SHA-256,
optimizer state and RNG provenance. Since the sampler changed, begin a new
balanced epoch at cursor zero; old weights and SOAP moments continue. Cohere runs
one balanced supervised epoch and one RL pass; Tiny runs three of each. These are
larger than the former natural-frequency epochs.

## Cohere memory correction

The prior cuSOLVER handle initialization failed when first used after a resumed
allocator filled up. Warming cuSOLVER exposed a separate CE allocation OOM.
Initialize the solver before model/optimizer loading, enable expandable allocator
segments, split planned SFT forward batches to at most 16 records, 256 padded
audio seconds and 2,048 padded decoder tokens, and accumulate their token-weighted
losses into the unchanged logical update. One long complete recording is always
retained. CE recomputes FP32 vocabulary softmax in 128-token chunks at backward,
reducing temporary workspace; CPU tests compare the complete loss and gradient
against dense CE. All trainable weights and SOAP state stay FP32.

## Faster RL and short-clip penalties

This is a project-specific critic-free sequence policy-gradient adaptation, with
PPO-style clipping, informed by [RLOO](https://arxiv.org/abs/2402.14740),
[REINFORCE++](https://arxiv.org/abs/2501.03262), and
[ASR MWER training](https://arxiv.org/abs/1712.01818). It is not an exact paper
reproduction or the previous token/critic/GAE PPO recipe.

Use two sampled alternatives per clip at ≤3 seconds, with leave-one-out reward
baselines. Longer clips use one sample and a historical EMA baseline per duration
bucket. Read the previous EMA before updating it, keeping the baseline independent
of the current action. Do not mean-center a single-sample batch into a zero
advantage. Scale advantages with an RMS floor and clip advantages to ±5 for
stability; retain raw task rewards and error counts in logs.

Use unrestricted temperature-1 sampling. Save no generation vocabulary score
history in production. Rescore the sampled sequence once with gradient; use its
detached value as the on-policy old probability. Short preflight compares this
scoring pass with actual cached-generation scores. All microbatches in a logical
update are sampled before any optimizer step changes the policy. Accumulate their
record-weighted gradients, clip once and apply one SOAP update. This removes the
former second reuse pass and repeated SOAP updates, not merely a value head: the
old value head was already small. Keep a 0.1 teacher-forced CE anchor. Cache the
immutable SFT reference as resident BF16 inference weights, with KL coefficient
0.02; the previous per-microbatch FP32 CPU/GPU reference transfer is removed.
This reference precision is an explicit change; the actor and its optimizer
remain FP32. Speed and memory must be measured on actual GPUs.

For each Train reference, compute un-clipped word substitutions S, deletions D,
insertions I, reference length N and character error rate CER:

`penalty = .6*S/N + .9*D/N + I/N + .3*CER`

Add `.15` for a nonexact ≤3s transcript, `.5` for an empty transcript with a
nonempty reference, and `.25` for reaching generation cap. Task reward is the
negative lowest penalty across the two Train references. Exact text has reward
zero. Extra insertions continue increasing the penalty past 100% WER. Repetitions
present in a valid reference carry no repetition penalty. The reward is deliberately
not the official clipped Dev SCTK metric. Short RLOO gradients compare candidate
quality; identical errors may have zero relative advantage, with CE still supplying
supervision. Full Dev remains evaluation-only.

## Validation and reporting

CPU tests cover exact full sampling coverage, equal bucket counts, bounded
within-bucket repetition, deterministic plans, safe microbatch preservation,
chunked CE/log-probability gradients, insertion/omission/empty/capped penalties,
natural disfluencies, and correct reward-gradient signs, including a single bad
rollout. Real Modal preflight restores full optimizer allocations, forces a SOAP
refresh at step 120, updates representative ordinary and longest complete audio,
and exercises short two-sample RL, accumulated ordinary RL and longest-audio RL.
Production is gated on this preflight. Throwaway validation updates are discarded;
production reloads the committed source checkpoint.

Dev1000 is retained every 1,000 actual optimizer updates. Save every epoch snapshot.
Full Dev and beam-4/8 decoding remain deferred until all fitting finishes, on the
same GPU function, with CPU-only official scoring. No separate evaluation GPU.
Local artifacts: `artifacts/asr_balanced_fast_rl_20261021/`.

# Cohere epoch-3 and Moonshine Tiny: full-weight SOAP and PPO continuation

Requested on 21 October 2026. Models, audio, training, generation and official
scoring stay on Modal; the host receives small progress and metric JSON files.
Remote root: `/runs/experiments/asr_second_order_20261021_v1` in
`sapc2-training-runs`. Existing experiments and submission ZIPs are independent.

## Parent checkpoints and coverage

- Cohere: original BF16 base, upcast to FP32, with the exact epoch-3 rank-32
  adapter merged in FP32; adapter SHA-256
  `6ea5beed98ea95d0a2f57536c35ab97c5cb716305cbdd1f560eb4832837357d3`.
  Archived adapter: private `vanshnawander/cohere-transcribe-sapc2-lora-20261014`,
  commit `74b3aa4cdaeb10d2c1b615e78dc8b874a57d3a18`.
- Moonshine Tiny: supervised epoch 5, step 6535, model SHA-256
  `352b7e4380b2447126aecf2dba05c68ca04461b1c553f8fe0c823363d9f5db12`.
  Archived model: private `vanshnawander/sapc2-asr-best-checkpoints-20261019`,
  commit `d85b6c107c2990fa6ea0e01bb9b4a1bae8180bc7`.

The October 19 cleanup archived the original snapshot files. Restore only the
needed pinned files directly from HF to Modal and verify hashes before loading.
Authentication uses a transient Modal secret from the existing HF login.

Use all 336,075 official Train recordings and their complete transcripts and
waveforms. Check official IDs, cache hashes and speaker disjointness. Cohere's
training processor supports whole files up to 185 seconds; its inference
processor retains native 35-second chunking. The longest Train clip is retained.
The sampler covers each record once per dataset pass; shuffle within duration
buckets and mix buckets across accumulated updates. Dev is exclusively for
metrics: all 47,929 recordings must be present before full scoring.

## Recipe

| Model | GPU | Supervised full-weight stage | PPO stage | SFT peak LR | PPO peak LR |
| --- | --- | --- | --- | --- | --- |
| Cohere | L40S | 1 full Train epoch | 1 full Train rollout pass | 5e-6 | 5e-7 |
| Moonshine Tiny | L4 / A10 fallback | 3 further full Train epochs | 3 full Train rollout passes | 1e-5 | 2e-6 |

All model weights, gradients, optimizer moments and preconditioner factors are
FP32. Forward computation uses BF16 autocast with activation checkpointing.
BatchNorm running statistics remain frozen; affine parameters train. Dropout is
disabled so rollout and update probabilities describe the same policy.

`asr_soap.py` implements a **one-sided blocked SOAP variant**: flatten matrices
by their final dimension, divide rows into blocks of at most 64, and accumulate
a Shampoo covariance per block. Adam moments operate in the corresponding
orthogonal eigenbasis. Refresh bases every 20 updates, rotating moments into
the new basis. Vectors use diagonal Adam. This is a deliberately memory-bounded
variant, rather than the unmodified vendored two-sided implementation. The
existing reference implementation and its provenance are in
`external/soap_optimizer`. CPU tests verify orthogonality, padded blocks, actual
learning and an identical optimizer trajectory after recovery.

SOAP betas are (0.9, 0.95), weight decay 0.01, gradient clipping 1.0. Learning
rates warm up and decay with cosine scheduling. Probe short, ordinary, long and
longest complete-file microbatches using real optimizer allocations before
selecting the fastest safe SFT policy. Tiny uses L4 with A10 fallback; Cohere uses L40S. Each model has one training GPU, also used for sequential Dev1000 inference. SCTK scoring uses CPU only.

## Teacher forcing and PPO

Supervised updates use the parent trainers' explicit aligned target construction:
BOS/prompt plus previous ground-truth tokens predicts the next target, with
prompt and padding loss masked and EOS included. Tiny's shared PAD/EOS ID is
masked by sequence length, never by token ID. Token-weighted accumulation avoids
making long and short batches contribute the same loss regardless of text size.

PPO uses genuinely sampled on-policy transcripts (temperature 1, unrestricted
sampling), a learned decoder value head, old action log probabilities and a
frozen reference model copied from the completed SFT stage. Check sampled
probabilities against a separate scoring pass. Responses include the first EOS
and exclude later padding. Whole audio remains present even if generation reaches
the explicit safety cap; capped responses are flagged and penalized.

Train reward is `1 - 0.7 * WER - 0.3 * CER`, using normalized, clipped
minimum-over-two-reference quick edit distance; capped outputs incur an
additional 0.25 penalty. This inexpensive **training reward is not the official
SCTK evaluation metric**. Add per-token reference KL cost with coefficient 0.02.
Use GAE (gamma 1, lambda 0.95), clipped PPO ratios and values (0.2), two rollout
reuse passes and an approximate-KL limit of 0.02. The value head is trained and
saved with optimizer recovery state; inference checkpoints need only ASR weights.

Compare pure PPO and PPO plus a 0.1 teacher-forced CE anchor on identical Train
examples and RNG states during smoke testing. The anchor maintains transcript
supervision during policy optimization; sampled rollouts remain necessary.
A short pilot checks numerical behavior, not a demonstrated generalization gain.

## Mandatory preflight and reporting

Production is gated on real model updates, encoder parameter changes, finite
loss/gradients, SOAP weight/optimizer/RNG recovery, valid PPO updates, bounded
memory and official SCTK scores for greedy/beam-4/beam-8 decoding of the same
32 Dev IDs. Failure records prevent declaring a pipeline successful. These are
throwaway model updates; production starts again from the verified parents.

The end-to-end matched-parent preflight has passed for both models. On the user's latest instruction, resume optimizer updates without repeating baseline decoding
or beam preflight. Evaluate fixed Dev1000 at 1,000 optimizer-update boundaries.
Save every epoch checkpoint, then evaluate all epoch snapshots on full Dev after
all SFT/PPO fitting finishes. Run final-stage full Dev with beams 1, 4 and 8 then.
Final evaluation runs on the same per-model GPU function, after the training
container exits; it never allocates a concurrent evaluation GPU. Durable decode
journals and completed CPU-score call IDs survive 19-hour continuation slices. Beam width and length penalty are recorded in immutable
evaluation configs; all capped/empty outputs remain in scoring. Tiny's GPU
final-window scores require separate CPU four-core runtime qualification before
using a new model in Track 2.

Recovery files contain full ASR weights, SOAP state, critic state, phase/epoch
cursor, queued evaluation metadata and Python/NumPy/Torch/CUDA RNG states.
Keep two recovery generations and immutable stage/epoch snapshots. Time slices
schedule continuation automatically. Changed production code/configuration must
not silently resume an existing run.

```bash
# Use the fi-bench Python with the process-local IPv4 transport wrapper.
python scripts/submission/modal_ipv4_cli.py run scripts/training/modal_asr_second_order.py --action inspect
python scripts/submission/modal_ipv4_cli.py run --detach scripts/training/modal_asr_second_order.py --action launch
python scripts/submission/modal_ipv4_cli.py run scripts/training/modal_asr_second_order.py --action status
# Resume only after a terminal failure; live call IDs prevent duplicate trainers.
python scripts/submission/modal_ipv4_cli.py run --detach scripts/training/modal_asr_second_order.py --action resume --family tiny
```

Local launch/status evidence: `artifacts/asr_second_order_20261021/`.
Launching a pipeline is not a claim that preflight or training completed.

## Training-priority handoff

Both models resumed from committed step 100; full-Dev baseline calls were
cancelled without deleting recovery state. The v4 CPU migration verifies prior
source identity, exact AST equality for data/sampling/model/loss/PPO functions,
and SHA-256 integrity of model and optimizer files. It changes evaluation timing,
not the optimizer, sampler, epoch cursor or training coverage. Previously passed
GPU preflight and selected batch policies are retained.

Full duration/error analysis is available at
`artifacts/cohere_error_analysis_20261021/REPORT.md`; it describes the immutable
parent model. The prepared Train-only 2,048-record focus probe has no Dev overlap
and has not changed the active sampler. New checkpoint gains remain unproven
until official scoring completes.

Cohere resume encountered `CUSOLVER_STATUS_INTERNAL_ERROR` creating the solver
handle on the first post-resume eigendecomposition at step 120. The Modal
wrapper now initializes the same-thread cuSOLVER handle with a 2x2 symmetric
eigendecomposition before loading model and optimizer allocations. This does
not change SOAP math or checkpoint state. The resume starts at committed
step 100; passing step 120 remains the production verification criterion.

# SAPC independent code and method audit

**Date:** 22 October 2026  
**Objective:** identify changes most likely to move a small, independently deployable ASR model below **10% WER**.  
**Scope:** `moonshine/`, local and Modal configurations, `modal_runs/`, manifests, and available local experiment artifacts. The competition scorer was inspected for comparison.  
**Changes made:** this report only. No source, configuration, data, checkpoint, or existing result was edited. No training, GPU inference, remote job, or paid service was launched.

## Assessment

The training infrastructure is a reasonable foundation, but the current compression ladder is not yet an evidenced route to sub-10% WER. The highest-value next experiment is **strong-teacher distillation into the existing Tiny model**, coupled with better long-audio handling and a fixed evaluation contract. Further aggressive shrinking should follow an accuracy recovery gate.

The best local RL artifact inspected reports **17.5025% quick Dev-1000 WER**. Reaching 10% from that result requires about **42.9% relative error reduction**; reaching below 10% requires slightly more. Small optimizer adjustments or another compression rung are unlikely to supply that entire improvement. This is an inference from the observed gap, not an impossibility claim.

`PLAN.md` reports an approximately 2B-parameter Cohere teacher at **8.41% full-Dev SCTK WER**. That result was not independently rerun in this audit and is not directly comparable with Dev-1000 quick scores. If reproduced under a common protocol, it is the strongest available supervision candidate. A student matching that teacher within 1.59 percentage points would meet the goal. Whether a 27M, 15M, or smaller student can do so remains an experiment.

Treat parameter count as a constraint to measure alongside accuracy. Establish the smallest successful model empirically; the evidence does not currently support promising sub-10% at 1–5M parameters.

## Evidence and validation

### Results actually available locally

| Artifact | Parameters | Recorded WER | Evaluation and qualification |
|---|---:|---:|---|
| Tiny initialization, SFT run step 0 | 27.1M | 18.7497% | Quick Dev-1000, archived result |
| `runs/sft_continue_v1/best/best.json`, step 500 | 27.1M | 18.1442% | Quick Dev-1000 |
| `runs/rl_tiny_v1/best/best.json`, step 400 | 27.1M | **17.5025%** | Quick Dev-1000; no full-Dev claim |
| `runs/from_modal/m24/best/best.json`, step 1300 | 23.77M | 22.0569% | Quick Dev-1000, trained on the remote data recipe |
| `PLAN.md` m15 result | 15.12M | 38.4% | Documentation claim; corresponding complete run was not present locally |

Archived evaluations often omit `window_seconds` and runtime provenance. These results describe recorded observations, not a newly standardized head-to-head benchmark. `runs/scratch/window_20/results.json` records 17.6295%, but the result file alone does not establish a checkpoint-matched window-size improvement, so it is not used as one here.

### Where the current Tiny makes errors

The existing read-only `runs/scratch/error_breakdown.py` was run against the saved RL step-400 predictions. It uses **uncapped** edit counts and its own reference tie handling; its overall 18.1% therefore differs from the 17.50% quick metric. This distinction must be retained when interpreting the table.

| Duration | Utterances | Uncapped diagnostic WER | Share of uncapped errors |
|---|---:|---:|---:|
| Up to 3 seconds | 91 | 14.6% | 2.5% |
| 3–8 seconds | 639 | 11.5% | 25.2% |
| 8–20 seconds | 222 | 22.2% | 35.1% |
| Over 20 seconds | 48 | 23.5% | 37.2% |

Recordings over eight seconds account for **72.3% of these errors** despite being 27% of the utterances. Substitutions are the largest error component: 12.4 percentage points of the 18.1% uncapped diagnostic total. Cerebral Palsy and Down Syndrome groups have diagnostic WERs of 26.2% and 23.0%, respectively. These are small-subset diagnostics, not reliable estimates for all speakers in each group.

**Implication:** investigate acoustic recognition and long-recording behavior before assuming that language-model decoding or vocabulary size is the main limitation. Long recordings contain more reference words, so report both their error share and their WER.

### Checks performed during this audit

- Parsed all 19 Python source files under `moonshine/` and `modal_runs/` with `ast.parse`; no syntax errors.
- Verified chunked CE against PyTorch CE on synthetic masked labels: loss difference **0**, maximum gradient difference **0**.
- Verified chunked KD against the explicit temperature-scaled KL expression: loss difference **0**.
- Loaded the existing tokenizer and confirmed that **128 distinct byte-token IDs decode individually to the same replacement character** before embedding transplantation.
- Confirmed that loading a **student-format teacher** consumes the CPU Torch RNG after the trainer's current resume restoration point. A plain HF teacher tested through the same helper did not consume it in this environment.
- Confirmed that different `eval_limit` values produce the same locked training recipe.
- Compared the same short waveform alone and padded in a batch containing a recording twice as long, with attention masks supplied. Teacher-forced logits differed by up to **1.5904**. The argmax at the three inspected positions did not change; this check does not measure a WER difference.
- Confirmed that `quick_score` silently accepts two reference rows with one hypothesis, reports two recordings, and scores only the paired row.
- Recomputed local manifest counts and hashes: **297,781 Train recordings / 775 speakers / 653.64 hours**, and **47,929 Dev recordings / 124 speakers / 106.62 hours**. Train/Dev speaker-name intersection was empty.
- Measured tokenizer expansion on every fiftieth Train target: **5,956 targets**, with **32.27% more tokens** under the 1,024-token tokenizer than the original tokenizer.

Checks used CPU execution, offline model loading, and disabled Python bytecode writes. Existing destructive or training-producing scratch tests, including `test_resumable.sh`, were read but not rerun. Existing CPU resume tests are useful evidence for their tested cases, not proof of all CUDA/KD/RL resume paths.

## Findings ranked by relevance to the goal

Priority P1 means address before a major new experiment or accuracy claim. P2 means improve before interpreting the affected experiment. These are experiment priorities; no catastrophic training defect was established.

### F1 — P1: the strongest teacher is absent from the active student recipes

**Type:** method limitation, confirmed from configuration and code.

**Evidence:** `moonshine/train.py:264–282` implements human-target CE plus optional same-vocabulary KL. Local ladder configurations use Tiny or m10v as teacher; Modal m24 uses Tiny, and m10s/m5s use m15s. The m15s vocabulary transition has `kd_weight: 0.0`. `PLAN.md:109–111` explicitly rejects teacher-generated targets on labeled Train audio.

This pipeline mostly transfers the current weaker model's behavior. A student can outperform its teacher, so the teacher's WER is not a hard mathematical floor. Nevertheless, repeatedly compressing a roughly 18–22% model provides no demonstrated mechanism for the required reduction toward 10%.

The blanket rejection of pseudo-label targets on labeled audio is too strong. Distil-Whisper uses pseudo-labeling with a WER quality filter; sequence-level supervision is useful for transferring the teacher's preferred output behavior even when reference transcripts exist. This is directly relevant ASR evidence, although it does not establish a result on SAPC. [Distil-Whisper paper](https://arxiv.org/abs/2311.00430)

**Recommendation:** compare human-label CE alone with a mixture of human CE and **filtered Cohere transcript CE**, starting from the best Tiny checkpoint. Retain the human target whenever the teacher is unreliable. Do not remove difficult recordings from the human-supervision stream merely because the teacher struggles with them. Cache teacher outputs with model and decoding hashes.

Teacher text can be retokenized by any student tokenizer. This makes sequence-level distillation practical across Cohere and Moonshine without pretending their token logits align. Direct token KL across different vocabularies or token boundaries is invalid without an explicit alignment method.

A fine-tuned Base teacher with an identical tokenizer is a useful comparison for token KL. It should earn that role through measured accuracy and student benefit, rather than becoming a mandatory intermediate step that may discard knowledge from Cohere.

### F2 — P1: checkpoint selection can compare different evaluation conditions

**Type:** verified configuration weakness plus measured model sensitivity.

**Evidence:** `moonshine/train.py:73–79` permits `eval_limit`, `eval_max_items`, and `eval_max_padded_seconds` to change across resumes. `evaluate():422–427` compares the resulting WER against the existing best without checking evaluation identity. `data.py:202–212` changes the subset with `limit`.

Changing from Dev-1000 to Dev-8 can therefore select a new best on a different dataset. Even changing only batch policy is not guaranteed harmless: the installed Moonshine encoder uses GroupNorm over channel/time dimensions, and padding changes the computation before the later attention mask can eliminate padding effects. The observed 1.5904 logit difference confirms that the evaluation batch composition matters in this runtime.

**Recommendation:** fingerprint the Dev manifest, ordered subset IDs, normalizer/scorer version, checkpoint, tokenizer, windowing, generation settings, precision, and batch policy. Use separate best-model histories whenever this contract changes. Compare representative recordings at batch size one and production batch sizes to quantify actual transcription sensitivity.

`moonshine/evaluate.py:106–120` should also require equal row/hypothesis counts and validate ID coverage before scoring or writing outputs. Its current `zip` behavior can conceal missing predictions. The current internal transcriber normally constructs one result per row; this is a missing assertion, not evidence that archived runs dropped rows.

### F3 — P1: long-audio training and decoding deserve an explicit experiment

**Type:** verified train/inference mismatch; contribution to WER remains to be measured.

**Evidence:** `data.py:89–101` cuts long recordings into disjoint windows. `evaluate.py:68–103` decodes each window independently and joins its text with spaces. Training in `make_batch` uses the complete recording with its complete target. Trainer evaluation does not expose a configurable window policy; it uses the evaluator default.

Hard boundaries can split words, remove linguistic context, and create substitutions, insertions, or deletions. Forty-eight Dev-1000 recordings exceed 20 seconds, and long recordings are a major contributor to the saved predictions' errors.

**Recommendation:** compare whole-recording decoding, the current 20-second policy, and VAD-aware or overlapping windows with tested text reconciliation. Use the same checkpoint, scorer, batch contract, and utterance IDs. Stratify errors around boundaries to determine how much of the gap is actually caused there.

If shorter windows win, construct aligned training segments or teacher-labeled segments with matching context. Do not assign a full-recording transcript to an arbitrary audio crop. Preserve slow speech and pauses when selecting segments; a generic VAD can remove quiet speech.

Report offline WER separately from streaming WER and stable-first-word latency. Whole-utterance context cannot substantiate a streaming accuracy claim.

### F4 — P1: compression is advancing before quality recovery is demonstrated

**Type:** method limitation and missing acceptance checks.

**Evidence:** `student.py:248–315` applies selected structural cuts immediately. `designs.py:91–106` contains rungs that change several axes together. `configs/ladder/*.json` specify fixed two-epoch schedules, while current Modal student configurations specify one epoch. `train.py:555–619` has no convergence or parent-quality gate. `PLAN.md` describes convergence-based promotion, but the code does not enforce it.

The trained m24 artifact remains at 22.06%, worse than the Tiny artifacts. Separately, `runs/students/m10_cut_from_m15/cut_report.json` points to `runs/students/m15_cut_from_tiny`, and m10v points to that m10 initialization. Those local artifacts form successive cuts of initialization checkpoints, not evidence that every parent was trained between cuts. They may be smoke artifacts, but should not be used as a production ladder without verification.

**Recommendation:** retain the best accuracy branch, then make one small cut and recover it before the next. Require parent checkpoint hashes, parent evaluation evidence, and a maximum tolerated WER regression. Do not promote a rung merely because its loss has plateaued far above the quality target.

Screen alternative layer selections on Train-held-out data. Keeping bottom/top layers is a hypothesis, not a universal optimum. Compare decoder-only pruning, FFN-only pruning, and later encoder pruning at equal measured latency or parameter count.

Minitron supports pruning followed by distillation, but it is language-model evidence rather than proof for this ASR architecture. Kyutai likewise stresses recovery between cuts. Its very low reported WER measures an ASR system transcribing **generated TTS audio**, not recognition of unseen dysarthric input. Its reward fine-tuning also uses differentiable audio rewards, unlike this project's discrete transcript policy gradient. The transfer is an experimental idea, not an accuracy guarantee. [Minitron](https://arxiv.org/abs/2407.14679), [Kyutai original post](https://kyutai.org/blog/2026-10-20-pocket-tts-small/)

### F5 — P2: the vocabulary transition loses information and changes the compute tradeoff

**Type:** verified initialization defect plus method risk.

**Evidence:** `tokenizer_switch.py:51–57` decodes each new token in isolation and averages the old embeddings of the resulting text. For 128 distinct byte tokens, isolated decoding produces the same Unicode replacement character. They consequently receive the same initialization. This does **not** mean the tokenizer cannot round-trip complete strings; the defect is in this transplant procedure.

Even for valid decoded strings, averaging old input embeddings does not preserve the old output probability distribution. The table is tied to the output head. Replacing 32,768 logits with 1,024 logits changes the partition function and changes what a prediction step represents. This transition should be treated as substantial decoder adaptation.

The small tokenizer produced **1.3227 times as many target tokens** in the measured sample. A smaller table can therefore require more autoregressive decoder steps. Parameter savings alone do not establish CPU speed gains.

**Recommendation:** compare a Train-derived, frequency-pruned subset of the original vocabulary that retains byte coverage against 1,024-, 2,048-, and 4,096-token vocabularies. An original-token subset still needs a proper ID mapping and target resegmentation; retaining token strings alone does not make KL automatically valid. Adapt a new vocabulary first on an unchanged strong model, then compress its body.

For byte-token transplantation, use byte-aware mappings or contextual occurrences rather than lossy isolated Unicode decoding. Compare the transplant with random initialization and short embedding/output-head adaptation. Measure WER, tokens per word, EOS behavior, cap hits, CPU real-time factor, and memory together. The audit did not establish how much of current WER this initialization defect explains.

### F6 — P2: pruning importance is narrow and includes padding

**Type:** confirmed scoring behavior; expected quality impact is an inference.

**Evidence:** `student.py:169–188` averages importance over all time positions without masks. `calibration_batch():349–356` selects only 64 recordings lasting 3–8 seconds. `cut_report.json` records dimensions and SVD energy, but not the selected calibration IDs or kept unit indices.

This underrepresents the longer and harder recordings identified in the saved error analysis. Decoder padding and padded audio features can influence the rankings. Activation magnitude also does not directly measure the change in recognition loss caused by removing a unit.

The vocabulary SVD at `student.py:317–328` minimizes a weighted table reconstruction objective. Its retained energy is not a certificate of retained next-token or sequence accuracy. A cut of an already rank-64 table can report 100% energy while earlier damage remains.

**Recommendation:** calibrate across multiple batches stratified by speaker, etiology, duration, and transcript length. Mask invalid positions at the corresponding feature resolution. Record calibration IDs, masks, kept indices, seeds, and parent hashes. Rank candidate cuts by held-out CE/KL and short recovery experiments, as well as free-running WER.

Before another large rank reduction, compare gradual rank reduction with temporary untied or separately adapted input/output factors. Preserve identity-cut and full-rank-factorization checks. Do not substitute a PCA rotation into this LayerNorm/rotary/convolution model without showing that the transformed computation remains valid.

### F7 — P2: the RL loss is a length-normalized heuristic, not the usual sequence-return estimator

**Type:** confirmed mathematical distinction; no claim that the heuristic cannot work.

**Evidence:** `rl.py:53–77` rewards per-utterance WER/CER. Lines 162–175 divide sampled token log-probabilities by response length, normalize advantages using the same sampled group, and clip them. The logged local RL improvement shows this can be useful, but does not validate it as an unbiased optimizer of corpus WER.

For expected sequence reward, the score-function term is advantage times the **sum** of response-token log-probabilities, including EOS. Dividing each candidate by its own sampled length changes the objective and can prevent a response-independent baseline from cancelling in expectation. Uniform utterance weighting also differs from corpus WER, which aggregates errors over reference words. The sampled length-averaged KL penalty is not the full trajectory KL.

**Recommendation:** compare the present objective against summed-log-probability REINFORCE/RLOO and an N-best minimum-WER objective, each with a CE/KD anchor. Log separate CE, KD, reward, reference-length groups, response/reference length ratios, and EOS/cap rates. Normalize learning-rate or gradient scale fairly rather than comparing raw coefficient values.

N-best MWER is particularly relevant: the original ASR work found it more effective than its sampling alternative and reported up to 8.2% relative improvement. That supports testing it as a refinement; it does not support expecting the entire roughly 43% reduction needed here from sequence training alone. [MWER paper](https://arxiv.org/abs/1712.01818), [REINFORCE/RLOO reference](https://arxiv.org/abs/2402.14740)

Sampling uses eval mode and rescoring switches to train mode. The tested teacher has attention dropout zero, so a dropout policy mismatch was not established for that checkpoint. Revisit this if nonzero dropout is introduced.

### F8 — P2: resume protects weights better than it protects model-selection state and provenance

**Type:** confirmed control-flow weaknesses; failure conditions are conditional.

**Evidence:** initial checkpointing occurs at `train.py:530–553` before baseline evaluation. Epoch checkpointing occurs at lines 612–615 before epoch evaluation. A better model exported after one of these saves can therefore be absent from `trainer.pt`'s saved `best` if the process crashes before the next checkpoint. Setup restores only that saved best metadata. A later worse result may then overwrite the actual best export.

`export_model():331–349` and `save_student():95–116` delete an existing destination before renaming the new directory. This creates a crash window for replacement of `best/`; it is not an atomic directory exchange. The unique-step checkpoint plus `latest.json` design is otherwise a useful recovery mechanism.

Additional resume concerns:

- Teacher/reference paths such as `.../m15s/best` are mutable. Only Train manifest content is fingerprinted. A retry can load a changed teacher or RL reference while the recipe string remains identical.
- `setup():479–495` restores RNG before optional helpers are constructed. The tested student-format teacher construction advances the restored CPU Torch RNG. This affects CPU stochastic training and future CPU augmentations; the audit did not demonstrate changed CUDA sampling from that CPU-only state change.
- Same-size vocabularies are not checked for identical token-to-ID mappings before KD. Shape equality in `losses.py` cannot catch this semantic mismatch.

**Recommendation:** save or reconcile best metadata transactionally, retaining the previous best until its replacement is complete. Snapshot immutable teacher/reference checkpoints and fingerprint weights, tokenizer mappings, special IDs, source, and dependencies. Construct helpers before the final RNG restoration. Add targeted crash/resume checks for model selection, student teachers, and stochastic objectives.

### F9 — P2: data weighting and environment drift make experiments harder to compare

**Type:** confirmed recipe differences and reporting gaps.

**Evidence:** local full duration balancing repeats the over-35-second bucket 16–17 times. Recomputed drawn audio is approximately **3,060 hours per balanced epoch**, versus 653.64 unique hours; the over-35-second bucket supplies about 46% of drawn audio. With `balance_max_repeats: 2`, drawn audio is approximately **1,051 hours**. Current Modal configurations use this cap, while local ladder configurations do not.

Token-weighted SFT/KD additionally gives longer transcripts more influence within each update. Equal bucket draw counts do not imply equal acoustic compute, token contribution, or speaker contribution. Thus equal epoch or update counts are not enough to compare methods.

The environment also differs:

| Component | Declared local requirements | Installed audit environment | Modal image |
|---|---|---|---|
| Transformers | 5.16.1 | 5.7.0 | 5.7.0 |
| Tokenizers | at least 0.23 | 0.22.2 | unpinned |
| Safetensors | at least 0.8 | 0.7.0 | 0.8.0 |

`requirements.txt` therefore does not describe the environment used for these local checks. Compatibility of the declared newer stack was not tested. `README.md` also describes Dev as 47.9 hours in one passage, while the manifest contains **106.62 hours**.

**Recommendation:** compare natural sampling and capped balancing with fixed unique audio, reference-token exposure, and GPU-hour accounting. Inspect speaker/etiology contributions before choosing additional reweighting. Log CE and KD separately, plus a fixed held-out teacher-forced loss; the current combined training loss cannot establish the plan's claimed overfit/underfit diagnosis.

Pin a tested environment, record runtime versions with each result, and reconcile documentation against the manifests. More relevant audio can help representation coverage or distillation even when the current model is not classically overfitting; `PLAN.md:129–133` makes that decision too categorical.

## Research-backed experiments to run next

These are proposed experiments, not changes made by this audit or predicted WER gains.

### 1. Establish one comparable baseline

Rescore Tiny SFT best, Tiny RL best, m24, and the strongest teacher on the same fixed tune subset with identical metric conventions. For each, sweep greedy versus a small beam and a few window policies. Keep the exported small model's inference footprint separate from any large-teacher analysis.

Use the existing Dev-1000 for rapid feedback, but keep a second speaker-disjoint validation partition for infrequent checks and reserve a final set from tuning. Repeatedly choosing the best of many Dev-1000 evaluations creates selection optimism. For finalists, report speaker-bootstrap uncertainty and full-Dev official scores. Public Dev remains development evidence, not an untouched test-set estimate.

Compute a small-beam N-best oracle WER for Tiny. If the correct transcript is often present, decoding/sequence training has a clear opportunity. If oracle WER is still high, prioritize acoustic supervision and representation improvement. The oracle uses references for diagnosis only; it is not deployable accuracy.

### 2. Transfer the best teacher's sequence behavior into Tiny

Start with a representative Train pilot including difficult and long recordings. Generate teacher transcripts, measure their agreement with human references, and compare human CE against a mixture including accepted teacher text. Tune the acceptance threshold on Train-held-out data; do not assume a general-domain threshold is optimal for severe dysarthria.

Keep human supervision for rejected pseudo-labels and report acceptance by etiology, speaker, and duration. This avoids silently converting quality filtering into exclusion of the hardest speech. Compare greedy and beam teacher decoding on the pilot before paying for full-Train generation.

Distil-Whisper's official recipe documents WER filtering, optional reuse of an unchanged frozen encoder, and sensitivity to training/decoding segment length. Those are useful controlled comparisons here. Its scale and architecture differ, so its training-step counts are not a SAPC prescription. [Official Distil-Whisper training recipe](https://github.com/huggingface/distil-whisper/blob/main/training/README.md)

The original sequence-level KD work also found that teaching preferred sequences could improve greedy decoding, although its experiments were machine translation. Treat that as supporting motivation, with the ASR study above providing the closer precedent. [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)

### 3. Improve acoustic supervision and augmentation

Test mild waveform speed/tempo perturbation and realistic noise or reverberation, retaining an unaugmented stream. Recompute duration masks and batching bounds after speed changes. For sequence KD, both audio views must still correspond to the same target; hidden-state alignment needs additional care when timing changes.

Speed/tempo augmentation has direct disordered-speech evidence, but benefits vary across speakers and tasks. Measure gains separately for the hardest groups instead of importing published absolute WER reductions. [Disordered-speech augmentation study](https://www.isca-archive.org/interspeech_2020/geng20_interspeech.html)

Moonshine consumes a raw waveform. Standard SpecAugment masks spectrogram time/frequency axes, so applying a frequency mask directly to this raw input tensor is not the same method. Latent feature masking is a separate ablation and needs correct masks and feature semantics. [SpecAugment](https://arxiv.org/abs/1904.08779)

If substitutions remain dominant, test masked encoder-state distillation or a training-only auxiliary CTC head before another decoder/vocabulary reduction. Match feature dimensions and frame rates explicitly; use a learned projection where necessary. Hidden-representation transfer has a speech-specific precedent in DistilHuBERT, but this proposed Moonshine adaptation remains untested. [DistilHuBERT](https://arxiv.org/abs/2110.01900)

### 4. Compress the recovered model and measure deployment cost

Only after a meaningful quality gain, compare one conservative decoder or FFN cut with its uncut parent under the same supervision and compute budget. For an unchanged copied encoder, a brief frozen-encoder recovery phase can isolate decoder adaptation before carefully unfreezing it.

Evaluate tokenizer adaptation as a separate branch. A staged smaller vocabulary or gradual factorization may work; the existing evidence does not establish which is superior. Measure latency at the actual CPU batch size and thread count, including decoder steps and tokenization. Quantization or compression should retain a separately evaluated accuracy checkpoint.

If sub-10% at a much smaller size remains out of reach, compare a pretrained/distilled encoder plus a compact CTC head as a separate architecture experiment. Earlier from-scratch CTC failures do not prove that pretrained acoustic representations cannot work. This branch should compete against Moonshine on the same accuracy, memory, and streaming contract.

### 5. Apply sequence-error training as refinement

After the supervised/distilled student improves, compare a short anchored MWER run with the current RL method. Select by the fixed WER protocol, not sample reward alone. Preserve the best supervised checkpoint so reward optimization can be rejected if it harms hard speakers or long-form stability.

## Suggested experiment order and decision rules

| Order | Controlled comparison | Advance when |
|---|---|---|
| A | Fixed evaluation, batch sensitivity, window/beam sweep, N-best oracle | Baseline provenance is complete and comparisons use one contract |
| B | Human CE versus human + filtered strong-teacher sequence CE on Tiny | Held-out WER improves at comparable compute without unacceptable group regressions |
| C | Best B recipe plus one augmentation or acoustic-distillation component | Improvement repeats and survives the second validation partition |
| D | One conservative cut versus the uncut best model | Accuracy recovers within a predeclared tolerance and CPU cost actually falls |
| E | Vocabulary adaptation as a separate change | WER, token expansion, EOS behavior, and latency jointly improve the tradeoff |
| F | Anchored MWER versus present RL | Fixed-protocol WER improves beyond run-to-run uncertainty |

Use **14%, 12%, and then below 10%** as quality milestones, not forecast outcomes. Reassess architecture and teacher transfer if a stage stalls. Predeclare a modest pilot budget for each hypothesis; compare equal teacher-generation cost and training cost where relevant. Run repeat seeds for finalists rather than exhaustively multiplying every early trial.

The proposed deliverable is a small model that meets the WER target on its own. Large-teacher rescoring or speculative decoding may diagnose opportunities, but including the teacher at inference changes the deployment model and must be accounted for separately.

## Secondary operational issues

These affect experiment cost or reliability more than the likely WER ceiling.

- `modal_runs/app.py:52–58,193–220`: budget usage is periodically written, but the final partial interval is not explicitly persisted or joined before final commit. The trainer's time deadline starts after setup. Per-function container limits allow benchmark, probe, and training allocations to overlap; there is no global dollar cap or same-run writer lock. Reconcile budget accounting and exclude concurrent writes to a run before relying on unattended limits. No remote accounting was changed here.
- `train.py:474–478`: loading optimizer state restores saved parameter-group options. If the intended new betas, decay, or preconditioning differ, the saved values can override them while the config advertises the new recipe. Explicitly decide which settings a warm start retains and log effective values.
- `losses.py` reduces FP32 softmax-buffer pressure, but the model still materializes full student logits and, for KD, full teacher logits. Further memory optimization would need chunked projection/loss or another validated strategy; the existing chunked-loss implementation itself passed the tested parity checks.
- `supervise.py:72–74`: stop decisions inspect the latest persisted state. A stale `stopped` or `time_slice` pointer from an earlier invocation can be mistaken for the current attempt's reason for exit if that attempt fails before a newer save. Associate terminal state with an attempt identifier.
- Promote useful scratch checks into repeatable validation later. In particular, the existing resume shell script prints equality results rather than asserting failure when weights differ, so successful shell completion is not itself a strict pass criterion.

## What to preserve

The code correctly shifts teacher-forced targets and identifies padding by length despite PAD sharing EOS. CE/KD accumulation is weighted by valid target-token count across update pieces. Frozen teachers run without gradients. Manifest hashing, deterministic subset selection, signal-aware checkpointing, and a cold-start control are useful existing choices.

The audit found concrete improvements to make, but did not find evidence that all poor student results originate from one coding error. The principal recommendation is to improve the supervision and evaluation of the current small model, then shrink only what the measured accuracy budget permits.

## Limits of this audit

Local artifacts are a snapshot, and some training logs were still being updated by existing work. Remote-only m15/m15s results and the historical Cohere result were not independently reproduced. No full-Dev decode, new training run, CPU deployment benchmark, or complete CUDA resume test was performed. No universal performance gain or guaranteed sub-10% outcome is claimed.

Source and configuration hashes were recorded for the inspected files and checked after report creation to verify that the audit did not change them. Reported web methods were checked against primary papers or their authors' documentation on the audit date; their results come from other datasets and must be validated on SAPC.

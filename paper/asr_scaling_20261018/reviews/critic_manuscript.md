# Independent manuscript criticism

## Status and scope

This is an independent Codex-agent advisory review, using the research critic principles in `/home/vanshnawander/Documents/autonomus-agent/orchestrator/prompts.py` (decision reconstruction, strongest null explanation, claim traceability, confounds, and falsification). **It is not an autonomous-framework critic/reviewer gate or an orchestrator approval.** The recorded framework literature sessions failed at provider invocation; the second session reports `status: error` and no Devin session ID, and its preflight records an unavailable local SearXNG endpoint. No successful provider-generated literature survey or framework scientific approval can be inferred from the launch files. The parent reports that failure separately. This review does not repair manuscript/code/training deliverables or launch experiments.

Reviewed: `main.tex`, all currently present `sections/*.tex`, `evidence/model_results.tex`, `evidence/latency_results.tex`, experiment/claim audit, bibliography, immutable 5M report/raw trace/runtime bytes, relevant trainer and evaluator paths, template/style identity, and sampled primary citations. `literature/related_work.tex` is still absent at the review snapshot, so literature prose is **not reviewed or approved** here. No final PDF had been supplied at the review snapshot.

## Decision reconstruction and strongest null

The paper's defensible contribution is a retrospective, development-set engineering case study: large-model adaptation succeeds within its own protocol; aggressive compression currently loses accuracy; fast CPU inference coexists with slow acoustic-text emission; checkpoint and package identity are audited. It is not a new model architecture or a model-size scaling law. The strongest null explanation for the size/accuracy ordering is heterogeneous pretraining, duration/text filters, tokenizer, optimization, decoding policy, and evaluation population. The manuscript largely acknowledges this null rather than claiming to disprove it, which is appropriate. The latency argument remains useful under the null because the same frozen 5M package has both millisecond compute measurements and delayed words, but the environment/population caveat below must be explicit.

## High-severity repairable findings

### F1. Abstract conflates CPU qualification compute with the official Docker timing execution

The abstract says, “In the official reference-runtime evaluation, the 5.87M model processes input chunks in 4.59 ms … yet has 698 ms median stable first-word latency.” `scripts/evaluation/modal_ctc_official_latency.py` copies the original `cpu_optimized/report.json` compute/accuracy values into its Docker report, then reruns paced Dev123. The compute origin is the CPU qualification image (`scripts/training/modal_ctc_track2_variants.py`: Debian/Python 3.12, ORT 1.23.2); the official Docker audit adds Python 3.11 and measures Dev123 timing. Copying fields into a report does not relocate the measurement.

**Fix:** Say “The CPU Dev1000 qualification measures 4.59 ms chunk p95; a separate official-Docker Dev123 evaluation measures 698 ms median stable TTFT.” In Section 5, retain both the different-population and different-environment distinction. Replace “refute … principal explanation” with “make CPU arithmetic an unlikely dominant explanation under the measured qualification conditions,” unless same-execution chunk timings are later available. No new experiment is necessary to report the existing evidence honestly.

**Acceptance:** Every compute number identifies the qualification environment; official Docker is attached only to measurements rerun there. No exact causal decomposition is implied.

### F2. Recognition score semantics are too far from the main results

Table 1 calls the scores WER/CER and says “official … dual-reference protocol,” while the crucial nonstandard aggregation is explained only in the appendix. These are clipped, per-record minimum-of-two-reference errors, not ordinary pooled single-reference corpus WER/CER. An ASR reader could otherwise misinterpret the headline 8.41%.

**Fix:** Add the exact implemented recognition metric in the main evaluation subsection: normalization/UNK handling, separate word/character reference minima, per-record clipping, and aggregation denominator. Derive the equation from the actual scoring implementation rather than assuming how averaging works. Label the table/headline as “official SAPC2 WER/CER” if necessary.

**Acceptance:** A reader can reconstruct the headline score's aggregation from the main paper without consulting code or an appendix.

### F3. Actual Parakeet Ultra provenance is not represented by the current bibliography

The only Parakeet model card in `references.bib` is NVIDIA's `parakeet-tdt-0.6b-v3`. The executed local checkpoint is `parakeet-ultra/model.safetensors`; repository guides identify [moondream/parakeet-ultra](https://huggingface.co/moondream/parakeet-ultra) as the model author/source, recommend Photon for inference, and disclose that this study instead uses Transformers with a constructed feature extractor and an unused VAD head. An ancestor card is not the actual checkpoint card.

**Fix:** Verify/cite the Ultra primary card; state the exact model source and available immutable revision/hash. Keep NVIDIA v3 only for a supported ancestry/general architecture statement, not as a substitute. Briefly identify the Transformers rather than Photon inference path, because it affects reproducibility of the reported score.

**Acceptance:** Model-source provenance matches the actual weight tensors and tokenizer; no implied reproduction of a different vendor decoder stack.

### F4. Related work and final artifact validation are incomplete at this snapshot

The manuscript inputs a nonexistent `literature/related_work.tex`, and the final PDF has not yet been reviewed. This is a concrete build/review gap rather than scientific dishonesty. The copied `neurips_2026.sty` hash matches the requested template exactly, and `[preprint]` is a reasonable draft choice. Anonymous placeholder authors and a supplied but unanswered checklist are acceptable for a user-requested draft, not a complete venue submission.

**Fix:** Complete and independently review the related-work section, build all LaTeX passes, inspect references/overfull content/figure placement, retain the actual failed-framework status, and do not describe this independent advisory as a passed framework gate. Check page limits and fill the venue checklist only before an actual submission.

**Acceptance:** A clean PDF exists with no undefined citations or missing assets; related-work claims are matched to primary sources; no fake framework `APPROVE` is introduced.

## Medium-severity reproducibility and interpretation findings

### F5. CTC equation omits executed length normalization

The equation defines the ordinary negative log likelihood, then writes a per-example human plus 0.2 pseudo-target objective. `pretrained_ctc_worker.loss_ctc` calls `F.ctc_loss(..., reduction='mean')`, which divides each example's CTC loss by its target length before averaging the batch. The pseudo-target subset mean is additionally multiplied by its fraction of the batch in `_ctc`, giving per-original-batch weighting. Distinct human/teacher target lengths therefore matter.

**Fix:** Keep the standard CTC definition but explicitly state the executed target-length normalization and batch reduction, e.g. a sum of `NLL_h/|y| + 0.2 m NLL_teacher/|y_teacher|` divided by batch size. Note separately that native KD is normalized by valid-frame confidence weights. Verify the 1M path uses the same reduction before assigning one equation to all variants.

### F6. Native recipe detail is insufficient to independently reproduce long continuations

The prose names optimizer, precision, augmentation, and recovery but not all native warmup/LR schedule/horizon, resumed branch epochs/updates, effective duration limits, weight decay, or initial source identity. Since schedule extension is a central engineering behavior, “more epochs” cannot be understood from a final epoch counter alone.

**Fix:** Add a concise recipe/history table in the appendix with initial source, retained blocks, number of records/hours, batch policy, optimizer/LR, distinct continuation schedule changes, update range, selection criterion, and evaluated checkpoint hash. Link source/config/plan hashes already in the ledger. Clarify native-26M initialization versus random 1M initialization.

### F7. Latency is repeatable from traces, but accuracy claims are not independently recomputed here

The raw 5M latency recomputation exactly matches the official scorer, all 123 final normalized transcripts match, zero early emissions are observed, and the runtime has zero right attention context. This supports latency-contract claims. Full-Dev accuracy is traced to reports, but this review does not rerun every SCTK result from predictions or inspect all per-record errors. “Artifact-audited” should not imply every score was independently rerun.

**Fix:** Distinguish source-report verification, metadata/hash verification, and full metric recomputation in the evidence inventory. Preserve missing raw predictions or immutable dependencies as explicit reproducibility gaps. Avoid calling all reports independently validated in the same sense.

### F8. Single trajectories and repeated Dev selection limit scientific strength

The manuscript appropriately admits unequal protocols, no matched gold-only native ablation, no seed uncertainty, teacher-exposed student Train holdout, and no untouched test set. These are not solved by a large number of recordings. Correlation within speakers matters; record-level bootstrap alone would understate uncertainty.

**Fix without new training:** State this is descriptive evidence, avoid causal distillation/compression/generalization conclusions, and add speaker-cluster confidence intervals if existing scored per-record predictions support them. Otherwise retain the absence of uncertainty prominently. Do not promote the slightly faster FP32 selection result as a statistically resolved speed difference; the current “negligible measured difference” wording is appropriate.

**Future discriminating tests:** Matched-data/budget architecture controls, gold-only vs sequence-KD vs frame-KD, teacher timing diagnostics, multiple seeds, speaker-group errors, and untouched-test evaluation. These are publication-strengthening experiments, not jobs authorized by this critique.

## Checks that passed and should remain

- The raw 5M Dev123 traces reproduce 594.983 ms first TTFT, 697.957 ms stable TTFT, and 59.430 ms TTLT exactly. First-to-stable gap median is zero; 91/123 share their first/stable event and 32/123 change the first word later. The manuscript correctly avoids subtracting population medians as a per-record decomposition.
- Stable-first-word scoring is based on the final hypothesis, not correctness. The paper correctly says that stable incorrect text is possible and that quantization or a small graph does not establish early accurate text.
- The reference sender queues its first chunk immediately. The text correctly avoids treating 100 ms cadence as a universal physical lower bound.
- Zero attention lookahead, 80 ms output grid, 16 ms frontend future support, and left-only 70-frame cache are grounded in exact runtime bytes and source. No confidence timer was found.
- Teacher exposure is disclosed: student Train-holdout speakers were in the all-Train Cohere adaptation; official Dev speakers are separated. Human labels remain when auxiliary transcripts are absent or rejected.
- Cohere sequence supervision is distinguished from frame-aligned native CTC KD. FastEmit/Ar-RNN-T are distinguished from CTC-specific peak advancement. No executed sub-100 ms result or general model-size failure theorem is claimed.
- Primary samples verified directly: [Minimum Latency Training](https://arxiv.org/abs/2211.02333) is indeed Interspeech 2022; [Bayes risk CTC](https://arxiv.org/abs/2210.07499) is ICLR 2023; [Peak-First CTC](https://arxiv.org/abs/2211.03284), [FastEmit](https://arxiv.org/abs/2010.11148), and [Ar-RNN-T](https://arxiv.org/abs/2011.03072) match the stated mechanisms/publication years. The Bayes-risk CTC entry is not confused with the separate Bayes Risk Transducer paper.
- No state-of-the-art, clinical fairness, hidden-test, equal-data scaling, universal quantization, or complete-corpus-overfitting claim is supported or implied by the current limitations wording.
- Original NeurIPS style bytes are unchanged; preprint mode is identified. Template styling alone does not certify compliance with every submission rule.

## Overall advisory verdict

The strongest useful result survives the obvious null: an audited small-model deployment can be computationally fast while still inaccurate and late in stable text. This is a worthwhile bounded engineering draft, not a validated new algorithm or a submission-ready controlled study. Repair F1–F5 before presenting the current draft as internally consistent; complete F4 before PDF delivery. F6–F8 and controlled experiments remain requirements for a stronger publication claim. This report does not grant autonomous-framework approval or claim a successful framework provider run.

INDEPENDENT ADVISORY: REJECT submission readiness; retain as a research draft after the stated provenance, metric, objective, and build repairs.

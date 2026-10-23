# Independent acceptance review of the manuscript

**Current disposition: DRAFT USABLE for the version identified in the final addendum below.** The initial review requested changes; those draft-blocking issues are now resolved.

**Initial disposition (superseded): needs changes before the draft handoff.** The empirical results and major limitations are supported; the remaining issues concern reproducibility, a missing optimizer citation, and reconciliation of the rebuilt PDF with corrected source. This is an independent manuscript audit using the framework's evidence and acceptance principles. It is **not** an orchestrator `APPROVE`, a completed external-provider review, or a recommendation for NeurIPS acceptance.

I previously curated the experiment evidence but did not write the manuscript. The critic is separate. Reviewed source hashes and the initial PDF hash are in `reviewer_version_initial.json`; that PDF has 13 pages and predates source corrections inspected during this review. A follow-up disposition must name the rebuilt artifact.

## Checks performed

1. Traced the main accuracy table and latency table to `experiment_ledger.json`, exact source JSON keys and downloaded canonical reports. Checked full Dev versus Dev1000/500/200/123, CPU versus GPU, merged versus unmerged Cohere, frozen versus latest checkpoint, and selected versus final training step. No invented main-table result was found.
2. Checked actual parameter counts and architecture definitions against preflight/config/ready artifacts. The final 1M is correctly identified as convolutional, the 2M and 5M retain specific FastConformer layers, and Qwen's full counted size is distinguished from its marketing label.
3. Inspected the actual CTC objective and native frame-KL implementation. Source corrections now describe target-length normalization, whole-batch teacher weighting, compatible native frame distributions, and rejection of the 1M feature-alignment proposal. The temperature-two KL and untempered blank weighting match code.
4. Verified failed 2M qualification from its raw report: 116/123 early emissions, 97.4229% WER / 92.5550% CER, 123/123 final matches. No apparent latency “success” is promoted from this failure.
5. Inspected saved raw latency analysis and plotting code. Stable TTFT, ordinary TTFT and TTLT definitions remain separate. The 91 unchanged / 32 changing first-word count, zero sub-100 ms stable outputs, paired gaps and plot tails match the evidence. The text correctly rejects subtraction of independent quantiles as a causal decomposition.
6. Inspected both figure PNGs and a rendered PDF page. Curves reflect the single-seed within-family full-Dev data and selected epochs. The original log has a 6.47-point overfull table; the writer is already correcting it. Inline citations in the first PDF lack preceding spaces in several places; the writer is correcting these too.
7. Targeted primary-source checks, rather than a repeat survey:
   - Peak-First: <https://arxiv.org/abs/2211.03284>, confirming framewise distillation advances posterior peaks.
   - Minimum-latency transducer training: <https://www.isca-archive.org/interspeech_2022/shinohara22_interspeech.html>, confirming Interspeech 2022, pages 2098–2102, DOI 10.21437/Interspeech.2022-10989. Its results concern a different transducer latency definition.
   - Cache-aware Conformer: official ICASSP 2024 program, <https://cmsworkshops.com/ICASSP2024/view_paper.php?PaperNum=7895>, confirming venue and authorship.
   - Moondream Ultra: <https://huggingface.co/moondream/parakeet-ultra>, confirming post-training from NVIDIA Parakeet v3, extra VAD head and Photon runtime distinction. Corrected source now cites the actual derivative rather than replacing its identity with the ancestor.
   - SOAP: <https://arxiv.org/abs/2409.11321>, confirming original method, authors and optimization setting. It must be cited for the actual refinement optimizer; its language-model pretraining speed claims do not establish ASR benefits.
8. Fetched the existing final GPU feature benchmark without launching compute. Saved `evidence/ctc_final_feature_benchmark.json` and checksum provenance. The correct remote path is `pretrained_medium/gpu_benchmark.json`; local historical `benchmark.json` is stale. The supported comparison is 192 items: 5,491.016 audio seconds / wall second and 94.76699% sampled NVML; 384 items: 5,054.693 and 97.30097%, each about 26 seconds. The narrow throughput/utilization statement is supported, not a whole-run utilization claim.
9. Read the autonomous framework's `orchestrator/roles.py` and reviewer principles in `orchestrator/prompts.py`, and inspected the actual failed provider status. The provider rejected its configured model; an idle critic or reviewer is not an approval. The manuscript properly discloses this boundary.

## Issues requiring resolution for this draft

### R1. Rebuild and freeze the corrected paper

The initial 13-page PDF predates source fixes to the abstract's compute-measurement boundary, CTC normalization, Parakeet provenance, citations and bibliography. Delivering that PDF alongside corrected sources would be inconsistent. Rebuild after all changes, check no undefined references/citations, inspect table widths and the relevant pages, and record the final PDF/source SHA-256.

### R2. Cite and identify the optimizer actually used

Parakeet refinement uses SOAP, but the inspected bibliography initially lacks its primary paper. Cite the original SOAP work and briefly distinguish its bounded matrix preconditioner / AdamW fallback implementation from generic AdamW. No claim that SOAP improves ASR over a tuned controlled baseline is justified by the short pilot.

### R3. Make training histories sufficiently recoverable from the paper

An evidence ledger is valuable, but the manuscript needs a compact appendix recipe table or paragraph with actual data eligibility, optimizer/LR, batch/accumulation limits and completed/selected steps for the main families. Particularly distinguish 1M selected step 109,000 from final 185,662, 5M packaged 97,500 from stopped 106,000, and the later Medium refinement's run-local 6,500 from the earlier full-Dev 6,500. Include the exact NVIDIA 26M source identifier/revision and original [70,13] context, rather than only citing architecture papers. Do not invent unknown historical settings.

### R4. Preserve quantitative evidence boundaries in the final source

The writer's current fixes should remain: 4.59 ms chunk P95 is from CPU Dev1000 qualification, whereas 698 ms stable TTFT is from a separate Docker-paced Dev123 run. The first abstract incorrectly joined these as a single official runtime measurement. The 1M row uses pinned reference code but not a demonstrated identical Docker environment. Tiny's 11,287-second deadline qualification used the older custom paced pass; its current official latency audit was separate. Corrected source appropriately distinguishes them.

## Nonblocking improvements

- Add the three-point Tiny distillation pilot to the appendix as a useful controlled negative result: parent WER/CER 19.43399/13.03391%, distilled epoch 1 19.61727/13.21544%, epoch 2 19.46679/13.11639%; the gate failed. The current qualitative statement is correct.
- Prefer published proceedings DOI/pages when verified, retaining arXiv URLs as accessible versions. An arXiv DOI with a proceedings venue is not fabrication, but direct canonical metadata is cleaner.
- Define what the 39 character classes include and record selected CPU package memory/graph sizes if deployment footprint becomes a central claim. The current parameter counts do not imply ZIP size because first/next ONNX graphs duplicate weights.
- Keep related work proportionate to the contribution: this is a retrospective systems study, not a new latency loss or model architecture proven superior to its closest alternatives.

## Experiments required before stronger publication claims

These are scientific gaps, not authorization to resume training. The user requested stopping Modal training until local data are available.

1. **Compression effectiveness:** matched data, teacher coverage, tokenizer/frame rate, update or compute budget, and at least a human-only versus sequence-KD versus native-KL control. Multiple seeds or uncertainty should support claims of improvement.
2. **Low-latency mechanism:** Train-derived first-word alignments, inference blank/posterior timestamps and a controlled emission objective. Measure official onset stable TTFT and separately named post-word-end delay; early wrong words are not success.
3. **Generalization:** untouched test data or an evaluation partition not repeatedly used for design/selection; speaker-level uncertainty and severity/demographic analysis before fairness or accessibility-benefit claims.
4. **Deployment completeness:** full CPU Dev accuracy and total deadline qualification for compact candidates; the existing Dev1000 + Dev123 contract checks do not establish full-Dev throughput for them.
5. **Efficiency:** comparable hardware, warmed lifecycle and power/energy or actual accounting before resource-superiority claims; short NVML samples do not establish fully used allocated GPUs.

No experiment proves both WER and CER below 20% for 1M / 2M / 5M, and none achieves stable first-word TTFT below 100 ms. The draft accurately treats both targets as unresolved. Additional experiments are not necessary to make an honest draft of the existing case study, but they are necessary for stronger causal, superiority, fairness or state-of-the-art claims.

## Acceptance criteria for a draft handoff

Resolve R1–R4, rebuild from the included sources, preserve all failed/null results and scope caveats, and record the final reviewed hashes. With those conditions met, the document is usable as a NeurIPS-style **research draft**. That disposition does not certify venue submission readiness, novelty acceptance, scientific completion or successful orchestration gates.

Disposition: NEEDS CHANGES — final rebuild, optimizer citation, and compact recipe/provenance additions pending verification.


## Final acceptance addendum — 19 October 2026

**Disposition: DRAFT USABLE.** This means the current document can be handed to the user as an honest NeurIPS-style research draft. It is not an accepted paper, a publication-ready scientific result, a completed official NeurIPS checklist, or a successful autonomous-framework approval.

I inspected the rebuilt 15-page PDF, extracted its text, checked the latest build log, inspected the corrected sources, and visually rendered pages 13–14 covering the source identifier, optimizer description and recipe table. The final log has no overfull boxes and no undefined citations or references. The long 26M identifier now wraps within the text block; the appendix table fits and remains readable. Figure review from the initial round remains valid because the plotted results and captions are unchanged in substance.

All draft blockers are resolved:

- **R1:** The rebuilt PDF includes the corrected source material, with a clean reference and layout check.
- **R2:** The bibliography includes the original SOAP paper, and the appendix explains bounded matrix preconditioning, refresh frequency and AdamW fallback without claiming controlled ASR superiority.
- **R3:** The appendix now records optimizer schedules, packing limits, completed / selected steps, state-preserving continuations, exact 26M source identifier/revision and context changes. It preserves the distinct 1M, native 2M / 5M and Medium run histories.
- **R4:** The abstract and latency section distinguish Debian CPU Dev1000 chunk compute from the separate official-Docker paced Dev123 measurements. They preserve the 1M environment qualification limit and Tiny's separate deadline and latency executions. The target-normalized CTC objective and whole-batch auxiliary weighting now match the implementation.

The useful Tiny distillation negative result is also quantified, with the failed selection gate retained. The manuscript discloses all major remaining scientific limitations and does not convert negative experiments into a successful low-error or sub-100 ms claim.

### Reviewed artifact identity

- Review completed UTC: `2026-10-19T15:07:16.157913+00:00`.
- `main.pdf`: **15 pages, 288,291 bytes**.
- PDF SHA-256: `96a2c060025b05eb58aa4959c72645f44507af094bcb7834aea2478da637b9f6`.
- Complete source, bibliography, table, build-log and PDF hashes: `reviews/reviewer_version_final.json`.

A subsequently reported best-WER 5M selection at step 102,000 is outside this frozen reviewed PDF. It must be labeled as a quick Dev500 selection, not substituted for the qualified step-97,500 CPU Dev1000 / Dev123 results. A later manuscript rebuild incorporating that metadata needs a new PDF hash; this review does not silently certify later bytes. The main reported package remains accurately pinned.

The prepublication experiments listed above remain necessary before stronger causal or deployment-completeness claims. They are not required merely to deliver an explicitly limited draft and are not permission to restart Modal training. No drive access, Modal operation or training launch occurred in this final review.

Final disposition: DRAFT USABLE — limited research-draft handoff for the exact version above; no orchestrator or venue approval implied.


## Final delta acceptance addendum — 19 October 2026

**Disposition remains DRAFT USABLE; this addendum supersedes the previous artifact hash.** I checked the added appendix paragraph against `evidence/5m_final_selection_20261019.json`, the rendered PDF text, README changes and the new build log. The 5M best-WER metadata is step **102,000**, quick Dev500 **52.0399% WER / 34.9669% CER**, selected SHA prefix `528d3d0b36a64aaf`. The paragraph correctly separates this selection-set result from the step-97,500 CPU Dev1000 / Dev123 package and the step-106,000 complete recovery. Main qualified metrics remain unchanged.

The copied export report contains older ancillary allocation/completion counters; only the independently explicit best-selection metadata and hash are used for this paragraph. Those old counters must not be used to infer a new completed training duration or epoch count. The new PDF has 15 pages and the build log contains no overfull boxes or undefined citations/references.

The README now describes paused downloads, a recovered read-only damaged drive, incomplete validation and the retained cloud backups. These are correctly presented as operational status rather than completed local training. This delta review does not independently certify physical-drive integrity or remote HF contents: I did not access the drive or Modal and made no external changes.

- Review completed UTC: `2026-10-19T15:19:28.872126+00:00`.
- Final `main.pdf`: **15 pages, 288,755 bytes**.
- Final PDF SHA-256: `00a8787f3e95d5aac642bc70e7cde19143c1315f5a9dd71a5b26f68de53a6178`.
- Updated complete source / README / evidence / bibliography / build hashes: `reviews/reviewer_version_final.json`. Previous reviewed hashes are retained in `reviewer_version_final_previous.json`.

Final disposition: DRAFT USABLE — exact latest artifact reviewed; no publication, orchestrator, storage-integrity or further-training approval implied.

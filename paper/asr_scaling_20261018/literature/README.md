# ASR literature extension and framework execution audit

This directory contains the manuscript's related work, a verified bibliography, and an auditable extension of the existing ASR survey. It is a **bounded claim-oriented review**, not a new systematic survey or a claim that all original experiments were reproduced.

## Manuscript inputs

- `related_work.tex`: 6 paragraphs, approximately 834 words excluding LaTeX commands.
- `references.bib`: 33 sources; research papers, model cards, official software/task documentation, and one explicitly identified personal technical blog.
- `outputs/literature/claims.csv`: the source and verification caveat for each load-bearing literature claim.
- `outputs/literature/sources.jsonl`: full bibliographic records and primary URLs.
- `outputs/literature/papers/*.md`: targeted notes for every included source; these distinguish the claim verified from unextracted quantitative findings and unperformed reproductions.
- `arxiv_metadata.json`: exact primary-page titles, full author lists, identifiers, access dates and page hashes for all 19 arXiv-linked papers.
- `outputs/literature/search_log.jsonl`, `search_attempts.jsonl`, `search_raw/`: actual bundled-local-SearXNG discovery and engine failures.
- `outputs/literature/protocol.md`: questions, inclusion/exclusion policy and stopping rationale.
- `outputs/literature/exclusions_and_uncertainties.md`: limits and distinctions that prevent misleading conclusions.

## What was reused

The existing framework is `/home/vanshnawander/Documents/autonomus-agent` (the folder name omits the second `o` in `autonomous`). Its `runs/asr-survey-20261011` records 217 sources, 206 downloaded PDFs and 106 unique discovery queries. Those counts are inherited provenance, **not independent validation of that entire survey**. We inspected its README, role definitions, role prompts, source index, final synthesis, and relevant paper notes, then checked the primary sources needed here. Input checksums are in `inputs_manifest.json`; retained PDFs reused by this extension are checksum-verified in our source records where available.

We did not inherit claims that a recipe is universally best, that no streaming work measures a particular failure mode, or that one latency objective universally dominates another. No generic 2026 ASR ranking is needed for the manuscript.

## Actual framework execution, including failure

The normal local service at port8765 was offline. We started an isolated service from the existing framework code on `127.0.0.1:8786`, using the existing `research-agents` environment and project-local workspace/log directories. Standard framework configuration loaded normally; no private environment values, credential-file contents or server passwords were printed or inspected manually. The initial secret-safe `/preflight` returned `ready=true`.

Actual session `asr-cpu-literature-20261018` was created with the declared pipeline `literature-survey -> critic -> reviewer`, 240seconds per agent and zero automatic retries. Devin immediately exited with `Unknown model: swe-2-high` and an empty `Available:` list. The model came from the framework's existing configuration, not an invented model selection.

A second isolated service used the README's stated default, `glm-5.2`, on port8787. Actual session `asr-cpu-literature-20261018-v2` failed with the same unknown-model error before performing literature work. Its preflight additionally observed a transient SearXNG timeout. Authenticated CLI status did not establish that either requested model was available; a bounded model-listing attempt did not return and was interrupted. No provider migration, credential editing, package installation, GPU allocation, remote experiment, or paid training was attempted.

The service processes were stopped. Requests, launch responses, preflights, final state, manifests and raw role traces remain under `framework_*`. `workflow_status.json` is the machine-readable status. **The orchestrated critic and reviewer did not execute; no orchestrator gate approval was obtained.** The parent task may perform independent manual-agent reviews using the framework's role requirements, which must be identified as manual-agent reviews rather than framework-generated acceptance.

## Fallback work that actually ran

The owner performed framework-structured literature collection with the bundled `orchestrator.searxng` helper and verified original source pages. Local SearXNG was initially degraded (one empty response with timeouts), later returned results. Some engines remained CAPTCHA-blocked or rate-limited; the ledger records this. Ten final category queries requested the helper's maximum100 results and retained all results the service returned, avoiding a fixed included-paper cutoff. Earlier bounded discovery attempts are retained as well.

Canonical identifiers already supplied by the user or existing survey were directly retrieved from primary pages. Important corrections include the distinction among Zhengkun Tian's Peak-First CTC, Jinchuan Tian's Bayes-risk CTC and Sanli Tian's CARL distillation; the separation of the 2025 SAP challenge from SAPC2; the original Moonshine checkpoint versus newer streaming releases; and Moondream Parakeet Ultra versus its NVIDIA checkpoint ancestor. Canonical source checks are separate from claims of our own model performance.

## Reproduction

Run research scripts only with the required environment:

```bash
/home/vanshnawander/miniconda3/envs/research-agents/bin/python paper/asr_scaling_20261018/literature/extend_discovery.py
/home/vanshnawander/miniconda3/envs/research-agents/bin/python paper/asr_scaling_20261018/literature/collect_metadata.py
/home/vanshnawander/miniconda3/envs/research-agents/bin/python paper/asr_scaling_20261018/literature/build_evidence.py
```

Discovery appends new observations; it does not erase prior failed calls. Metadata verification requires exact title matches and nonempty author lists. Bibliography construction refuses failed primary arXiv metadata. These commands do not start models or training. The surrounding paper build performs LaTeX/BibTeX validation.

## Claim boundaries

No source's reported benchmark number is copied into our empirical results. In particular, Qwen's advertised92ms average TTFT and published CTC token/peak delays are not evidence of sub100ms CPU onset-to-stable-first-word latency under SAPC2. The intended manuscript contribution is a reproducible development/measurement audit, including failed and underfit variants; it is not a new distillation loss, a controlled scaling law, or a guarantee that OCR-level model size attains OCR-like accuracy in speech.

# Bounded extension protocol

Date: 2026-10-18. Scope: prior work needed to explain the existing ASR development history and official CPU streaming measurements, not a new state-of-the-art survey.

Research questions:

1. Which established mechanisms support compact CTC architectures, streaming caches and causal conversion of OCR-inspired blocks?
2. Which teacher supervision mechanisms remain valid when an autoregressive 2B teacher supervises frame-indexed CTC students?
3. Which work directly changes CTC emission timing, and how does it differ from RNNT latency regularization?
4. What separates small CPU kernel times from stable first-word emission time?
5. Which dataset, normalization and model-family distinctions are necessary to avoid misleading comparisons for atypical speech?

Inclusion: original papers, author-hosted papers, publisher abstracts/metadata and canonical implementation/model/task documentation supporting a specific manuscript claim. Foundational work has no lower date boundary; the upper boundary is 2026-10-18. Follow original-paper citations from the previously retained ASR survey and user-provided canonical URLs. Distinguish peer-reviewed papers, preprints, model cards, software and a personal blog.

Exclusion: third-party summaries where a primary source is available; papers not needed for these questions; unknown metadata; benchmark claims that cannot be tied to a matching model/release/metric. Do not import the previous review's broad best-method recommendations or universal negative statements. No cross-paper accuracy or latency leaderboard is produced.

Discovery: the bundled `orchestrator.searxng` helper is used for category and adversarial queries, with query/result ledger and raw payloads. Initial bounded queries retained eight or six results per query; the final category pass asks for the helper's API maximum of 100 and retains every returned result. The count of citations is not a stopping rule. Known URLs from the user and source identifiers in the previous survey are direct retrieval/verification, rather than newly discovered search results. A transient empty SearXNG response with all engines timed out is recorded as degraded discovery, not evidence of absence. Later queries returned results despite some engines remaining suspended/CAPTCHA-blocked.

Verification: exact arXiv title and full author list are extracted from primary HTML metadata and page hashes recorded. Publisher metadata is preferred when available, including original SAP author spelling. Claims used in the paper are checked against the original abstract, relevant method text or official source code/documentation. Existing local PDFs are checksum-verified where reused. Notes explicitly state the scope of verification: these are targeted evidence notes, not a claim of a complete new full-text systematic survey or reproduction of each published experiment. No secondary snippet supplies a substantive claim.

Stopping rationale: the defined mechanism categories have directly verified primary anchors, the OCR/ASR and original/streaming model distinctions are resolved, and the adversarial search identifies directly relevant CTC delay work. Further generic ASR papers would not add support to a new manuscript claim. Because search engines were partly degraded and the actual Devin stages could not launch their configured models, completeness or independent orchestrator gate approval is not claimed. Remaining uncertainty is recorded in exclusions and workflow status.

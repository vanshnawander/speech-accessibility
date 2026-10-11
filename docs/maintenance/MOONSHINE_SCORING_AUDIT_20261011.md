# Moonshine scoring audit — 2026-10-11

## Reported submission

The supplied table lists submission **975245** (`moonshine_streaming_best_cer.zip`,
2026-10-10 22:57) as **Finished**, with no displayed score. Submission 974297 is
separately marked Failed. The supplied stderr is not identified by submission ID.
Hosted scoring stdout, output files, and `scores.json` were unavailable.

## Findings

- The `%s`, pointer-comparison, and format-size messages are warnings from
  compilation of SCTK, the scoring toolkit. Neither submission contains SCTK
  build code. Compiler warnings alone do not establish that scoring failed.
- `sh: 0: getcwd() failed: No such file or directory` means the shell's current
  directory could not be resolved. A removed working directory is a possible
  cause. The supplied log does not identify which command emitted it or its exit
  status, so a fatal scorer failure cannot be established from this line alone.
- The submitted model and setup do not delete directories or change the calling
  process's working directory. The setup already contains the corrected isolated
  CPU PyTorch 2.9.1 environment.
- The [official competition policy](https://xiuwenz2.github.io/SAPC2-website/)
  says Test1 results are released within three days of submission. A submission
  made October 10 can still be within that window on October 11. This is a
  possible explanation for the blank score, not proof of the hosted outcome.

## Verification performed

Both current local ZIPs were read in full. Their layouts and every member's
SHA-256 match the packages previously tested with real CPU chunk decoding in
the competition container. Reading the complete members also checks ZIP CRCs.

| Archive | Verified package SHA-256 |
| --- | --- |
| `artifacts/moonshine_streaming/moonshine_streaming_best_cer.zip` | `f85f50bafe8bad92d12b9afc90417661f28c69dd0b950366f28c06c5cac6ffb5` |
| `artifacts/moonshine_streaming/best_wer_submission.zip` | `3f7c5fafd08d280ccf09811564687fd57eb662f4ac4ef9d91d58cf215abeebf6` |

The official local `SAPC-template/utils/evaluate.py` pipeline, using the installed
SCTK `sclite`, successfully scored **123 saved CPU streaming predictions per
checkpoint**, returned exit status **0**, and wrote WER/CER metrics JSON files.
Inference was not rerun for this audit. These are local Dev subset checks, not
the hosted Test1 results or a reproduction of the complete private scorer.

Evidence is in `artifacts/moonshine_streaming/scoring_audit_20261011/report.json`
and each checkpoint's `scoring.log` and `metrics.json` in the same directory.

## Hosted follow-up

If the score remains blank after the published three-day window (approximately
October 13 for submission 975245), ask the organizers to inspect scoring stdout,
scorer exit status, and `scores.json` for that submission. If their process deletes
its working directory, subsequent subprocesses should start in an existing
absolute directory, and cleanup should happen after leaving the build directory.
The exact server-side correction requires their scoring source or execution logs.

No submission defect was found that justified changing the model or rebuilding
the already verified ZIPs. The local archive check cannot establish which bytes
were uploaded to Codabench; that requires the hosted submission artifact.

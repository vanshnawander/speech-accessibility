# Repository reorganization

The October 2026 reorganization moved 46 root Python modules into five workflow
groups, grouped guides under `docs/`, moved the four inference templates under
`submissions/`, and placed the private Box env file under `config/`.

Use [layout_migration.json](layout_migration.json) to translate an old filename
or folder into its current path. For example:

```text
modal_moonshine_full_dev.py -> scripts/evaluation/modal_moonshine_full_dev.py
package_moonshine_track2.py -> scripts/submission/package_moonshine_track2.py
submission_track2_moonshine/ -> submissions/track2/moonshine/
MOONSHINE_SELECTED_EVAL.md -> docs/guides/MOONSHINE_SELECTED_EVAL.md
box.env -> config/box.env
```

Local imports, repository-root resolution, Modal upload sources, test imports,
and maintained Markdown commands were updated with the moves. Training and
inference bodies were preserved; the new docstrings explain their contracts.
Modal's existing flat helper layout and volume destinations remain compatible.
Local tool helpers now resolve the Modal executable from the active Python
environment instead of a personal absolute home-directory path.

Downloaded datasets, dependencies, checkpoints, completed reports, and upload
ZIPs retain their locations. Earlier DOCX documents and raw log/JSON records are
preserved originals; use the Markdown guides and this map for current commands.

The root [README](../../README.md) is the navigation entrypoint, and
[DEVELOPMENT.md](DEVELOPMENT.md) explains how to extend the reorganized layout.

## Verification

The reorganization was checked in `fi-bench` with 31 passing tests, including
the existing extraction, resume, checkpoint retention, and SCTK checks. New
layout tests cover every Modal image upload source, local commands from another
working directory, flat remote helper imports, packaging defaults, and active
Python environment tool resolution.

All maintained Python sources compile. All maintained local Markdown links
resolve. The 309 workflow, example, and inference functions and classes have
docstrings. Structural comparisons against the pre-move source verified the
implementations in all 46 workflow modules and four inference templates,
allowing only intended path changes and docstrings.

The relocated Parakeet training, Moonshine training/evaluation, merge, and local
evaluation launcher commands passed their CLI help checks without starting GPU
jobs. Both existing Moonshine upload ZIPs match their previously recorded
SHA-256 hashes. The private Box env file retains mode 0600.

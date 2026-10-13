# SOAP optimizer

Unmodified optimizer source from https://github.com/nikhilvyas/SOAP,
commit `a1e553530fde97d0e6b307d7c82ac6d38b072340`.
See `LICENSE` and `PROVENANCE.json` for licensing and file hashes.

The Moonshine refinement worker uses FP32 parameters and bounded factors, and
compares this optimizer with AdamW before selecting a full-training recipe.
The optimizer initializes its matrix preconditioners on the first call without
updating those weights. Checkpoint state includes moments, factors and bases.
The CPU recovery test checks an identical optimization trajectory after restore.

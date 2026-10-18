# Competition inference templates

Each template contains the competition-required `Model` class and its dependency
setup script. Packaging scripts copy the required weights into an upload ZIP.
The source template folder alone may not contain all the weights for an upload.

| Template | Interface | Packaging entrypoint |
| --- | --- | --- |
| [track1/cohere_lora](track1/cohere_lora/model.py) | GPU whole-recording Cohere inference with complete merged BF16 weights | `scripts/training/modal_cohere_lora.py --action finalize`, then `scripts/submission/finalize_cohere_submissions.py` after download |
| [track1/ultra_lora](track1/ultra_lora/model.py) | GPU `Model.predict(wav_path)` with the base model and LoRA adapter | `scripts/submission/finalize_modal_track1.py` |
| [track1/ultra_merged](track1/ultra_merged/model.py) | GPU inference using merged Parakeet step 4600 weights | `scripts/submission/package_merged_track1.py` |
| [track1/ultra_full_step0300](track1/ultra_full_step0300/model.py) | GPU inference using full-finetuned step 300 weights | `scripts/submission/package_full_step0300_track1.py` |
| [track2/moonshine](track2/moonshine/model.py) | CPU five-method streaming interface, partial callbacks, and final text | `scripts/submission/package_moonshine_track2.py` |

The source of truth for the required interfaces is the
[Track 1 guide](../SAPC-template/track1_starting_kit/README.md) and
[Track 2 guide](../SAPC-template/track2_starting_kit/README.md).
Track 2's current Transformers wrapper re-decodes growing audio windows; it is
not the native Moonshine ONNX incremental runtime.

Ready-to-upload ZIPs are under `artifacts/`. See the
[artifact index](../artifacts/README.md) and
[Moonshine submission results](../artifacts/moonshine_streaming/SUBMISSION_RESULTS.md)
for the selected packages and validation evidence.

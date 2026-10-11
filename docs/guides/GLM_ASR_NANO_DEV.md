# GLM-ASR-Nano zero-shot Dev evaluation

## Full Dev result, 6 October 2026

The zero-shot, one-request-per-recording run scored **23.8907% WER** and
**17.6183% CER** on all **47,929 official Dev recordings** (106.6167 audio
hours). This uses the competition's normalized dual-reference SCTK scorer.
The final report is in the Modal `sapc2-training-runs` volume at
`evaluations/glm_asr_nano_2512_zero_shot_dev_v1/full/results.json`, with
predictions and resume history in the same remote folder. The completed
[Modal run](https://modal.com/apps/mlsys-conf/main/ap-x4l2DzV41V5E47DEesqXAI)
resumed the final 2,057 recordings and ran scoring. The result can be read
without downloading files through the `--action status` command below.

This workflow evaluates the public `zai-org/GLM-ASR-Nano-2512` checkpoint on
the official SAPC2 Dev manifest without fine-tuning. The model and audio are
loaded only inside Modal. Predictions, status, and SCTK score files remain in
the `sapc2-training-runs` Modal volume under
`evaluations/glm_asr_nano_2512_zero_shot_dev_v1/`.

The audited `research-release/SAPC2-train-dev/manifest/Dev.csv` has 47,929
recordings and SHA-256
`c61a993372b6195099c56fab7d9c5ffc4f72dd23caeb266740b51eb081fa4b96`.
The worker checks that hash and reads whole, prepared 16 kHz PCM WAV files from
`sapc2-prepared`. GLM's processor accepts audio arrays and handles its internal
feature windows. Each complete recording is supplied in one transcription
request. Decoding is greedy with `transformers==5.16.1` and BF16 weights.
Length-sorted batches are bounded by both recording count and total padded
audio time. A short audio-dependent generation cap prevents one unfinished
hypothesis from holding an entire batch; any hypothesis reaching that cap is
retried by itself. The maximum generation allowance is 1,536 tokens, with a
500-token minimum for individual retries.

The model was staged in a Modal volume at revision
`61ba4e0b3309b6656edea3e93e419f7bd5c61957` with weights SHA-256
`b8af83ccf6b34dfc7921cedcc46d4a6dc6aaffa661b8f71b44e3a2ff60a90a91`.
The original full run began on an L40S with batch 8. After a checkpointed
resume it used an A10 with batch 64 and an 800-second padded-audio limit. The
remote `config.json` records each change and the prediction count at the
transition. The job is resumable: rerunning `validate` skips saved predictions.
The first **3,520** predictions used L40S and batch 8. The remaining
**44,409** predictions used A10 and batch 64, with checkpointed decoding
settings recorded in `config.json`. No local model, audio, or prediction files
were downloaded for this experiment.

Scoring uses the template's `utils/evaluate.py`, SCTK `sclite`, competition
normalization, and the clipped minimum of the two normalized references for
WER and CER. It requires every official Dev ID before scoring.

From the repository root, using the configured `fi-bench` environment:

```bash
conda run --no-capture-output -n fi-bench modal run --detach scripts/evaluation/modal_glm_asr_nano_dev.py --action validate --batch-size 64 --padded-audio-seconds 800
conda run --no-capture-output -n fi-bench modal run scripts/evaluation/modal_glm_asr_nano_dev.py --action status
```

The 32-recording smoke sample scored 31.06% WER and 20.41% CER. The five
longest recordings scored 64.22% WER and 63.87% CER when each was supplied as
one whole clip. These samples are diagnostic checks and are not the full Dev
score.

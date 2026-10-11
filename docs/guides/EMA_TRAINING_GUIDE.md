# Exponential moving averages in ASR training

Prepared for the SAPC2 speech accessibility project — 3 October 2026.

## 1. What is EMA?

An exponential moving average is a running average that gives recent observations more weight than older observations. If the new value is x and the previous average is m, the update is:

`new_average = decay × previous_average + (1 − decay) × new_value`

For example, with decay 0.95, an old average of 0.70, and a new loss of 1.10, the updated average is 0.72. One difficult batch changes the curve modestly. A sustained increase across many batches changes it substantially.

The weight of an observation k updates ago shrinks in proportion to `decay**k`. EMA does not use a fixed window with a sharp cutoff.

## 2. Two different uses of EMA

| Use | What is averaged? | Why use it? | Does it change the trained weights? |
| --- | --- | --- | --- |
| Loss EMA | One scalar loss per optimizer update | Makes noisy learning trends easier to see | No |
| Model weight EMA | A separate copy of model parameters | Provides another model to evaluate and potentially deploy | The live model still follows ordinary optimizer updates; its EMA copy is different |

Our running Parakeet trainer currently implements **loss EMA only**. Its update is `0.95 × old_ema + 0.05 × current_loss`. The first observed training loss initializes the average. Each current loss averages the two microbatch losses for one effective batch of 32 recordings. The EMA value is saved in `resume.pt` and restored after interruptions.

The logged `train_loss_ema` does not mean we are deploying averaged model weights. The trainer selects its best adapter by heldout validation loss. Its periodic Dev WER is measured by decoding actual recordings.

The parallel Qwen run also logs loss EMA, rather than model weight EMA.
Parakeet's TDT loss and Qwen's token cross-entropy have different meanings;
compare their recognition quality using WER/CER on the same recordings.

## 3. How loss EMA helps

ASR batches differ in duration, transcript length, speaker, speech severity, and acoustic difficulty. Raw loss can jump even when training is progressing. A smoothed curve makes a lasting improvement or deterioration easier to recognize.

Record raw loss as well as EMA. EMA can lag behind a recent change and hide a single catastrophic batch. A nonfinite raw loss or gradient must still fail immediately; smoothing does not make it safe.

Loss EMA is a monitoring tool, not a direct measure of recognition quality. It cannot establish that the model generalizes. Compare heldout loss and decoded WER/CER, too. In this project, the heldout set contains 200 recordings from Train speakers excluded from optimization, and the fixed Dev sample contains 200 recordings from separate Dev speakers.

## 4. Model weight EMA

Ordinary training computes gradients and updates the live parameters θ. After a successful optimizer update, maintain shadow parameters:

`ema_weights = decay × ema_weights + (1 − decay) × live_weights`

Gradients and optimizer moments belong to the live model. The shadow model receives no gradients. Evaluate the live and shadow models separately, and export whichever performs better on the predefined validation criterion.

Weight averaging can reduce variation along the optimization trajectory. Research reports improved generalization, consistency, and robustness in its studied settings; that does not prove an improvement on our dysarthric ASR data. Treat it as a measured experiment. [EMA dynamics and benefits paper](https://arxiv.org/abs/2411.18704).

It cannot fix incorrect labels, speaker leakage, broken loss masking, an unsuitable learning rate, or inadequate training coverage. It also does not increase model capacity.

## 5. Choosing the decay

The following half-lives are mathematical consequences of the EMA recurrence, not benchmark results. Half-life is `log(0.5) / log(decay)`.

| Decay | New observation weight | Approximate half-life in EMA updates |
| --- | --- | --- |
| 0.95 | 5% | 14 |
| 0.99 | 1% | 69 |
| 0.999 | 0.1% | 693 |
| 0.9999 | 0.01% | 6,931 |

A larger decay smooths more but adapts more slowly. A decay of 0.9999 may track changes poorly in a short fine-tuning run. A practical first experiment is 0.99 or 0.999, evaluated against the ordinary checkpoint; these are starting choices, not proven optima for this task.

Count optimizer updates, not microbatches. With gradient accumulation of two, update weight EMA once after both backward passes and the successful optimizer step. For the same averaging horizon measured in recordings, if effective batch size increases by a factor k, the corresponding decay is approximately `old_decay**k`.

You can begin weight averaging after warmup or increase its decay gradually. Initialize the shadow weights from the live model at the chosen start. Do not initialize them to zero and silently omit bias correction.

## 6. A runnable PyTorch example

The companion file `examples/ema_training_example.py` demonstrates gradient accumulation, ordinary optimization, FP32 shadow weights, evaluation, and checkpoint resume on a small CPU model. It illustrates the mechanism; it is not an ASR trainer.

The essential training order is:

```python
loss = model_loss / accumulation
loss.backward()
# After all microbatches for this optimizer update:
optimizer.step()
ema_model.update_parameters(model)
optimizer.zero_grad(set_to_none=True)
```

PyTorch provides `AveragedModel` and `get_ema_multi_avg_fn`. Without an explicit EMA averaging function, `AveragedModel` defaults to equal-weight averaging. Reconstruct the decay function when resuming because the averaging function is not included in its state dictionary. [PyTorch 2.9 averaging API](https://docs.pytorch.org/docs/2.9/generated/torch.optim.swa_utils.AveragedModel.html).

Store FP32 shadow weights when small updates might disappear in BF16 rounding. GPU storage is convenient if it fits; CPU storage saves VRAM but adds transfers. Each FP32 shadow parameter costs four bytes, excluding buffers and serialization overhead. Measure the actual trainable parameter count rather than assuming the model's advertised size includes every component.

With FP16 gradient scaling, an overflow can cause the optimizer step to be skipped. In that case, skip both the EMA update and scheduler advancement for that attempted step. The runnable CPU example does not use a scaler.

## 7. Correct validation and checkpointing

Evaluate both models in inference/evaluation mode with identical audio processing and decoding. Keep validation selection separate from the repeatedly inspected Dev sample. Choose the winning model using heldout validation, then report Dev WER/CER. Repeatedly tuning on Dev can make its score optimistic.

Save the live weights, optimizer, scheduler when present, global step, sample order/cursor, random states, EMA weights, EMA update count, decay, and EMA start policy. If training resumes, restore all of these. An interruption must not reset the EMA silently. Exporting EMA weights for inference and keeping a complete resume checkpoint are separate operations.

If swapping shadow weights into the live model for evaluation, restore the live parameters even when evaluation raises an exception. A separate model avoids that swap. Normalization buffers need an explicit policy; frozen buffers can be copied, while changing BatchNorm statistics may require recalibration. The current Parakeet recipe keeps its frozen backbone in evaluation mode because training-mode dropout caused unstable TDT losses during prior tests.

## 8. EMA with LoRA

The Parakeet adapter trains 786,432 parameters. An FP32 shadow of just those parameters is approximately 3 MiB, much smaller than copying the entire backbone. Averaging only trainable adapter tensors is therefore a sensible experiment for a future run.

There is a subtle distinction: a LoRA update is proportional to `B × A`. Averaging A and B independently does not generally equal averaging the merged `B × A` weight updates. Averaging the factors along one continuous training trajectory is a practical method, but must be evaluated. Do not combine unrelated adapters with this method and assume equivalent behavior.

Adding weight EMA midway through this already running Parakeet experiment would create a new averaging history. It would not recover the missing EMA of previous updates. The current run therefore continues with its existing recipe; a future experiment should record its EMA start step and compare against the ordinary adapter fairly.

## 9. Our ASR measurements and next tests

These measurements use the same fixed 200-recording Dev sample and quick dual-reference scorer. They are not official leaderboard scores or evidence about CPU streaming latency.

| Model/checkpoint | Dev recordings | WER | CER | What was tested? |
| --- | --- | --- | --- | --- |
| Parakeet Ultra before adaptation | 200 | 24.47% | 16.70% | Baseline decoding |
| Parakeet Ultra LoRA, step 500 | 200 | 20.29% | 14.19% | Adapted decoding |
| Parakeet Ultra LoRA, step 1500 | 200 | 19.36% | 13.08% | Later adapted decoding |
| Qwen3-ASR-1.7B before adaptation | 200 | 20.49% | 14.34% | Baseline decoding |

Qwen and adapted Parakeet are close on this small sample. A difference of 0.20 percentage points alone cannot establish a reliable winner. Compare paired utterance errors, preferably bootstrap by speaker, and use a larger reserved evaluation before making a final model choice.

Qwen's baseline is promising enough to test adaptation. The next gate is a bounded full-weight training smoke: verify supervised target formatting, loss and gradients, optimizer updates, memory, export, reload, and transcription. Four updates only test the training path; they do not establish successful adaptation. A later pilot should evaluate at least 200 heldout recordings and the same Dev sample. Full training should follow measured improvement and a throughput/memory benchmark.

The official Qwen guide recommends targets such as `language English<asr_text>transcript`. Our preparation now follows this format. It also explicitly passes `padding_side="right"` to both processor calls during training: changing only the tokenizer setting does not override this processor's default. Padding is masked through the attention mask, preserving EOS targets even when pad and EOS token IDs coincide. Real single-recording and eight-recording target audits passed. [Qwen fine-tuning guide](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md).

Streaming needs a separate test of chunk handling, partial transcript stability, latency, CPU memory, and competition API compatibility. Offline Dev WER does not prove suitability for the CPU streaming track. The Qwen repository documents both recognition and streaming capabilities; our deployment still needs its own measurements. [Qwen3-ASR repository](https://github.com/QwenLM/Qwen3-ASR).

## 10. What to remember

Loss EMA makes the learning curve easier to interpret. Weight EMA creates another checkpoint candidate. Neither guarantees lower WER. Train the live model normally, update shadow weights after successful optimizer steps, save EMA state on resume, and keep the EMA model only when fair validation supports it.

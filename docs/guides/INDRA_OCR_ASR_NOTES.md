# Indra OCR ideas for CPU streaming ASR

Reviewed the user-requested [Indra repository](https://github.com/datalab-to/indra),
cloned at `external/indra`, commit
`3d773aeedc5d79d1d0a2a04007a9075cd71a59f4`. Inspected its runtime code and
the actual `rec.onnx` published at model revision `v3.1.1`. Graph metadata and
SHA are recorded in `artifacts/indra_review/graph_summary.json`.

## Architecture verified from the graph

The recognizer has about 1.24M parameters and is convolutional CTC. Its graph
contains 52 convolutions and no recurrent or attention operator:

1. A `[128, 1, 32, 4]` stem collapses the 32-pixel image height and strides four
   pixels along the line, producing 128-channel sequence features.
2. Ten residual blocks use 128-group depthwise width-9 convolution, 128→256
   pointwise expansion, HardSwish, squeeze/excitation (256→64→256), and
   256→128 projection.
3. A 128→1678 CTC head produces greedy IDs, peak probabilities and valid lengths
   inside the exported graph. The host removes blanks and consecutive repeats.

The width-9 convolutions have symmetric `[4,4]` padding. Each squeeze/excitation
gate uses a masked mean over the complete valid line. These operations see
future sequence positions. For audio streaming, a corresponding design needs
left-only convolution caches and a causal gate, such as prefix sum/count state.
Changing those operations requires training and causal-equivalence validation.

The public checkout provides inference, preprocessing and vocabulary helpers.
It does not provide the recognizer training program, optimizer, full data recipe
or a verified teacher-distillation method. The Hub's `model.safetensors` is a
float-weight artifact for parameter counting; its config is a deployment file
list rather than a reconstructible PyTorch architecture definition.

## What transfers to this experiment

| Verified implementation | ASR use |
| --- | --- |
| [`width_batches`](../../external/indra/indra_ocr/rec_preproc.py) limits width ratio, batch size and padded area | Our training planner now limits audio-duration ratios to 1.3 above two seconds, along with padded-seconds and attention-memory bounds. It shuffles complete batches globally each epoch. Every recording is retained exactly once per epoch. |
| [`pipeline.py`](../../external/indra/indra_ocr/pipeline.py) uses ONNX CPU sessions, one inter-op thread and controlled intra-op threads | Exported native ASR encoder steps with their real caches; verified numerical and decoded-text parity before considering deployment. CPU thread settings are applied after NeMo restores the model. |
| The recognizer graph returns greedy IDs rather than full vocabulary tensors | A second preflight now exports the ASR CTC projection/argmax too. Its standalone NumPy/ORT runtime matched five complete streaming transcripts and incremental frontend features. Trained-model validation is still required. |
| [`rec_preproc.py`](../../external/indra/indra_ocr/rec_preproc.py) shares crop rules between training and inference | Retain the checkpoint's exact log-mel definition; validate incremental frontend parity. Keep augmentation online during training. |
| [`vocab.py`](../../external/indra/indra_ocr/vocab.py) rejects unsupported labels | Keep explicit tokenizer/CTC feasibility audits and report exclusions. |

Their page-worker parallelism improves throughput across independent pages.
For one live speech stream, measure chunk p95 and visible-token delay directly;
pages/second is not evidence of per-stream ASR latency. Their confidence filter
also is not an established threshold for impaired speech recognition.

## Measurements and current training state

On the **unadapted** ASR checkpoint, two fixed-chunk ONNX graphs passed twelve
combined length/cache-history cases. The largest absolute tensor difference
was 0.000118. On five Dev recordings, the full incremental transcript matched
the Torch decoder. On that same CPU run with one thread:

| Backend | Chunk median | Chunk p95 |
| --- | ---: | ---: |
| Torch | 35.24 ms | 72.27 ms |
| ONNX encoder + Torch CTC head | 11.87 ms | 23.87 ms |

These are processing timings for 100 ms input chunks. They are not official
TTFT/TTLT results or trained ASR accuracy. Trained weights still require export
parity, WER/CER and paced-stream validation before choosing this backend.

Cohere completed 259,522 of 279,349 selected training recordings; 248,881
transcripts passed the auxiliary-target filters. All records retain their
human labels. CPU feature staging precedes the sustained GPU benchmark and eight planned
epochs within the unchanged training-time cap. The updated duration planner and existing causal/recovery checks passed
29 tests before GPU training started. The experiment's $30 cap remains in place.

A future very small student could use this depthwise/pointwise structure with
causal pooling and the existing audio frontend. Its ASR accuracy remains an
experiment to establish. The current pretrained Conformer provides the first
accuracy baseline; OCR weights and OCR benchmark scores do not establish that
an equally small speech model will recognize this population adequately.

A subsequent paired unadapted-checkpoint run measured Torch chunk p95
62.74 ms, FP32 ONNX 21.67 ms, and MatMul-only INT8 ONNX 13.98 ms. INT8
changed one of five transcripts, so it cannot be selected by latency alone.
The standalone NumPy/head-fused preflight measured p95 33.31 ms on a separate
CPU run, despite its smaller dependencies. These measurements justify testing
backends with the trained weights on the same CPU; they do not establish the
fastest final package or acceptable trained accuracy.

## Requested 1M companion (implementation/preflight in progress)

The user explicitly requested keeping both architectures. The new
`indra_ctc.py` model has **1,062,215 parameters**: 80→128 causal kernel-5
stride-two stem, ten width-128 depthwise kernel-9 residual blocks with
128→256→128 pointwise transforms and 256→64→256 SE, plus a 39-character
CTC head. Dilations `(1,2,4,1,2,4,1,2,4,1)` provide about 3.5 seconds
of left context. Per-frame LayerNorm and FP32 prefix SE sums/counts make the
computation causal. Output frames are 20 ms; the common centered frontend
still needs its real samples. Parameter count does not establish TTFT.

The character audit retained exactly the same **279,349 recordings**,
**560.65 hours**, **855 speakers** and **248,881 filtered Cohere targets**
as the pretrained companion. No new teacher pass or feature extraction is
needed. Online SpecAugment, BF16 computation, FP32 normalized CTC, fused AdamW,
gradient checks, warmup/cosine scheduling, complete-recording duration packing
and optimizer/RNG/cursor recovery are included. The GPU benchmark and training
share one container so the 32GB host feature cache is loaded once.

Model causality, bounded state, whole/chunk equality and CTC gradients passed
local tests. Nine local dynamic ONNX chunk/cache cases matched logits within
1.2e-6 after explicitly preserving evaluation mode through export. The complete ONNX runtime passed six full-waveform cases (three official Dev
recordings, at both 1600- and 733-sample arrivals). Centering the known fixed
log-mel floor before input LayerNorm fixed ONNX variance cancellation on near
silence; the normalization remains mathematically translation invariant. A
near-silence cached ONNX regression test now covers that case.

The CPU preflight measured median **1.56 ms**, p95 **1.72 ms**, with FP32
graph size **4,292,410 bytes** and MatMul/Gemm INT8 graph **1,420,539 bytes**.
These are untrained-model processing measurements, not ASR accuracy or TTFT.
The bounded small-model GPU run was then launched with a sustained benchmark
gate before updates. No trained small-model accuracy is claimed yet.

The Conformer benchmark selected 192 records / 1536 padded seconds: about
5491 useful audio seconds per wall second and 94.77% mean NVML utilization.
384 records reached 97.30% utilization but lower useful throughput (5055).
Its actual training additionally includes checkpoint and evaluation overhead;
the benchmark percentage is not an end-to-end allocation measurement.

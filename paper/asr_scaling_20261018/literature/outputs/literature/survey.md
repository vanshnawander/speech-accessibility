# Mechanism-oriented synthesis for the ASR development audit

This is the owner-authored bounded extension described in `protocol.md` and `../../README.md`, after two actual framework launch failures. It has no orchestrator gate approval. It is deliberately narrower than the inherited217-source streaming-ASR survey.

| Evidence category | Primary anchors | Claim supported | Boundary |
|---|---|---|---|
| Sequence alignment | Graves2006CTC | Unsegmented training via path marginalization and low-cost greedy decoding | Does not itself impose causal acoustic context or early emission |
| Acoustic architecture | Gulati2020; Rekesh2023; Noroozi2024 | Local/global acoustic modeling, efficient subsampling, explicit stateful caches | These mechanisms and their published benchmarks do not establish this project's small-model accuracy |
| OCR/pronunciation inspiration | Indra canonical implementation; Edwardsson2026 | Small CTC systems and efficient ONNX deployment are practical in their own tasks | Indra graph is noncausal along the line; neither source establishes accessible English ASR quality |
| CTC distillation/alignment | Kurata2019; SanliTian2022; ZhengkunTian2023; JinchuanTian2023; Li2025 | Spike alignment, blank handling and emission timing require explicit treatment | Three different Tian papers; no new CTC emission objective is claimed implemented here |
| RNNT latency | Yu2021FastEmit; Mahadeokar2021; Shinohara2022 | Transducer emission objectives can control latency trade-offs | RNNT lattice objectives and token delays are not CTC losses or SAPC2 stable first-word metrics |
| Teacher/adaptation | Hinton2015; Kim2016; Hu2022; Cohere model card | Soft targets, sequence targets and low-rank adaptation are distinct mechanisms | Teacher text-position logits cannot be equated to acoustic CTC-frame logits; LoRA does not shrink merged inference architecture |
| Training regularization/optimizer | Park2019; Vyas2024SOAP | Established feature masking and preconditioned optimization context | Their presence is not proof of appropriate small-model regularization, fitting or ASR gains |
| Task/datasets | UASpeech2008; TORGO2012; SAP2025; SAPC2 official specification | Accessible ASR has multiple distinct corpora and evaluation conventions | Different releases, speakers, prompts and metrics cannot be pooled |
| Baseline identities | OriginalMoonshine2024; newer streaming documentation; Whisper; ParakeetUltra; Qwen3ASR; GLMNano | Identify different pretraining/decoding families and exact checkpoint ancestry | Evaluated, adapted, packaged and CPU-qualified are different statuses; NVIDIA Parakeet ancestor is not Ultra checkpoint |
| Deployment/measurement | ONNX Runtime; Shangguan2021; SAPC2 scorer | Kernel time, emission, word stability and finalization must be measured separately | INT8 savings and model size do not guarantee stableTTFT gains |

No published numerical result is reproduced by this literature work, and no external benchmark value is inserted into the project's empirical tables. The manuscript's positive/negative measured results come from its own artifact-backed audit. The literature establishes mechanism names, assumptions and the limits of interpretation. All additional experiment proposals in `ideas.md` are unexecuted recommendations, not results.

There is no contradiction between millisecond CPU chunks and hundreds of milliseconds of onset-to-stable-first-word latency: the former times computation on received input, whereas the latter additionally depends on which acoustic evidence has arrived, posterior emission, word completion and publication/stability policy. This is a measurement interpretation, not a measured causal attribution of all delay to one component. Instrumentation is required to identify the components quantitatively.

The current1M/2M/5M/27M/600M/1.7B/2B history changes data coverage, initialization and objectives as well as capacity. It is useful evidence about development failures and deployment trade-offs. It does not identify a capacity scaling law or prove an accuracy ceiling for a particular parameter budget.

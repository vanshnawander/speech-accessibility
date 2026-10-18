"""Build the paper bibliography and bounded, explicitly scoped evidence notes."""
from pathlib import Path
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
PRIOR = Path('/home/vanshnawander/Documents/autonomus-agent/runs/asr-survey-20261011/outputs/literature')

CLAIMS = {
 'gulati2020conformer': ('Conformer combines convolutional local modeling and self-attention.', 'Architecture section and abstract', 'Neither the architecture nor its published LibriSpeech results establish atypical-speech performance for a 1M student.'),
 'rekesh2023fastconformer': ('Fast Conformer redesigns subsampling and attention for efficient speech recognition.', 'Abstract; architecture and limited-context-attention sections', 'Reported speedups depend on the evaluated architecture and hardware; do not transfer numerical gains to this CPU package.'),
 'noroozi2024streaming': ('Explicit context restrictions and activation caches enable stateful streaming with CTC or RNNT heads.', 'Abstract; cache-aware architecture description', 'A bounded cache alone does not guarantee early, correct word emission.'),
 'yu2021fastemit': ('FastEmit regularizes sequence-transducer emissions without external alignments.', 'Abstract and method section', 'This is transducer/RNN-T work, not an implemented CTC loss or a guarantee for SAPC2 stable TTFT.'),
 'mahadeokar2021alignment': ('Alignment-restricted RNN-T constrains emission positions using audio-text alignments.', 'Abstract and alignment-restricted loss section', 'The method uses external alignment information and an RNNT lattice; applying its idea to CTC requires a new implemented objective.'),
 'shinohara2022minimum': ('Minimum-latency transducer training augments the loss with an expected latency term.', 'Abstract and expected-latency method section', 'Reported WSJ/token latency must not be equated with onset-to-stable-first-word latency.'),
 'li2025delayedkd': ('Delayed-KD aligns offline and streaming CTC posteriors with a temporal alignment buffer.', 'Abstract; Temporal Alignment Buffer method', 'Reported Mandarin chunk/emission latency is not SAPC2 stable TTFT, and no replication was run here.'),
 'kurata2019guiding': ('CTC posterior spikes can be temporally inconsistent across models, obstructing framewise fusion and distillation.', 'Abstract and guided CTC training method', 'Matching vocabulary alone does not establish aligned frame posteriors; cross-model losses need temporal checks.'),
 'hinton2015distilling': ('Soft teacher probabilities can supervise a smaller student network.', 'Abstract and distillation method', 'General distillation evidence does not establish accuracy gains for this ASR teacher/student mismatch.'),
 'kim2016sequence': ('Sequence-level distillation trains on complete teacher-generated outputs.', 'Abstract and sequence-level distillation section', 'Original experiments are machine translation; teacher transcripts used here are sequence targets, not framewise Cohere logits.'),
 'hu2022lora': ('LoRA trains low-rank updates while freezing pretrained weights.', 'Abstract and low-rank adaptation method', 'Parameter-efficient adaptation does not shrink the merged model into a CPU student.'),
 'park2019specaugment': ('SpecAugment masks time and frequency regions of speech features.', 'Abstract and augmentation policy section', 'The original augmentation policy is not necessarily optimal for a one-to-five-million-parameter student.'),
 'moonshine2024': ('Original Moonshine is a compact encoder-decoder Transformer using RoPE and variable-duration audio.', 'Abstract and model architecture section', 'Original Moonshine Tiny is distinct from newer cache-aware Moonshine Streaming releases.'),
 'radford2023whisper': ('Whisper studies large-scale weakly supervised speech recognition.', 'Abstract; training-data and architecture sections', 'Its standard benchmark results are context rather than direct SAPC2 comparisons.'),
 'zheng2025sap': ('The 2025 SAP Challenge evaluates ASR for diverse speech disabilities using SAP recordings.', 'Abstract; challenge data and evaluation sections', 'This is the 2025 challenge, not the later SAPC2 CPU streaming benchmark; data sizes and metrics differ.'),
 'tian2023peakfirst': ('Peak-First CTC uses framewise distillation to shift posterior peaks earlier.', 'Abstract and peak-first regularization method', 'Zhengkun Tian is the first author, not Jinchuan or Sanli Tian; peak-latency gains do not prove sub100ms stable TTFT.'),
 'tian2023bayesrisk': ('Bayes-risk CTC introduces preferences over CTC alignments, including early emissions.', 'Abstract and Bayes-risk criterion', 'Jinchuan Tian is the first author; this is separate from Peak-First and CARL distillation.'),
 'qwen3asr2026': ('Qwen3-ASR provides foundation-model-based recognition with offline and streaming inference support.', 'Abstract and canonical Qwen3-ASR model card', 'The reported average TTFT of the 0.6B model is not evidence of CPU onset-based stable-first-word TTFT below100ms for the 1.7B checkpoint.'),
 'vyas2024soap': ('SOAP combines Shampoo-style preconditioning with Adam in the preconditioned basis.', 'Primary abstract and optimizer method', 'Cited as a 2024 arXiv preprint without guessing a publication venue; its optimizer evidence does not independently establish an ASR gain in this project.'),
}

SPECIAL = [
 dict(key='graves2006ctc', title='Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks', authors=['Alex Graves','Santiago Fernández','Faustino Gomez','Jürgen Schmidhuber'], year=2006, venue='ICML', doi='10.1145/1143844.1143891', url='https://www.cs.toronto.edu/~graves/icml_2006.pdf', source_type='research_paper', claim='CTC marginalizes blank/repetition alignments and admits greedy best-path decoding.', location='Sections 3.1, 3.2 and 4.1', caveat='Best-path decoding is approximate; CTC does not by itself enforce causal acoustics or early emission.'),
 dict(key='tian2022carl', title='Knowledge Distillation For CTC-based Speech Recognition Via Consistent Acoustic Representation Learning', authors=['Sanli Tian','Keqi Deng','Zehan Li','Lingxuan Ye','Gaofeng Cheng','Ta Li','Yonghong Yan'], year=2022, venue='Interspeech', doi='10.21437/Interspeech.2022-775', pages='2633--2637', url='https://www.isca-archive.org/interspeech_2022/tian22_interspeech.html', source_type='research_paper', claim='Blank elimination and consistent acoustic representation learning address spiky CTC distillation targets.', location='Publisher abstract; method in linked paper', caveat='Not the same authors or mechanism as Peak-First; not implemented or reproduced here.'),
 dict(key='shangguan2021latency', title='Dissecting User-Perceived Latency of On-Device E2E Speech Recognition', authors=['Yuan Shangguan','Rohit Prabhavalkar','Hang Su','Jay Mahadeokar','Yangyang Shi','Jiatong Zhou','Chunyang Wu','Duc Le','Ozlem Kalinli','Christian Fuegen','Michael L. Seltzer'], year=2021, venue='Interspeech', doi='10.21437/Interspeech.2021-1887', pages='4553--4557', url='https://www.isca-archive.org/interspeech_2021/shangguan21_interspeech.html', source_type='research_paper', claim='Parameter count and compute proxies can be weak predictors of user-perceived latency; emission and endpointing matter.', location='Publisher abstract; latency decomposition and experiments', caveat='Their user-perceived latency metric is not numerically interchangeable with SAPC2 onset-to-first-word stability.'),
 dict(key='kim2008uaspeech', title='Dysarthric speech database for universal access research', authors=['Heejin Kim','Mark Hasegawa-Johnson','Adrienne Perlman','Jon Gunderson','Thomas S. Huang','Kenneth Watkin','Simone Frame'], year=2008, venue='Interspeech', doi='10.21437/Interspeech.2008-480', pages='1741--1744', url='https://www.isca-archive.org/interspeech_2008/kim08c_interspeech.html', source_type='research_paper', claim='UASpeech introduced an isolated-word dysarthric speech resource for universal access research.', location='Publisher abstract', caveat='The original paper reports collection conditions; do not infer current release speaker counts or SAP utterance performance from it.'),
 dict(key='rudzicz2012torgo', title='The TORGO database of acoustic and articulatory speech from speakers with dysarthria', authors=['Frank Rudzicz','Aravind Kumar Namasivayam','Talya Wolff'], year=2012, venue='Language Resources and Evaluation', doi='10.1007/s10579-011-9145-0', url='https://link.springer.com/article/10.1007/s10579-011-9145-0', source_type='research_paper', claim='TORGO provides acoustic and articulatory recordings from dysarthric speakers and matched controls.', location='Publisher abstract and canonical University of Toronto database description', caveat='TORGO and UASpeech are distinct corpora; neither was used as training data in these reported SAPC2 runs.'),
 dict(key='cohere2026', title='Cohere Transcribe: cohere-transcribe-03-2026 model card', authors=['{Cohere Labs}'], year=2026, venue='Hugging Face model card', doi='10.57967/hf/8653', url='https://huggingface.co/CohereLabs/cohere-transcribe-03-2026', source_type='model_card', claim='Cohere Transcribe is a 2B Conformer encoder and Transformer decoder trained with supervised token cross-entropy.', location='Model-card architecture, training-objective and limitations table', caveat='Primary implementation documentation, not a peer-reviewed architecture paper; autoregressive text-position logits are not CTC frame logits.'),
 dict(key='indra2026', title='Indra OCR: CPU optical character recognition model and inference implementation', authors=['{Datalab}'], year=2026, venue='Software and model card', url='https://github.com/datalab-to/indra', source_type='software', claim='The Indra recognizer is a small CTC convolutional model deployed through ONNX Runtime.', location='Pinned repository README and local rec.onnx graph inspection, docs/guides/INDRA_OCR_ASR_NOTES.md', caveat='Symmetric convolution and full-line squeeze/excitation are noncausal along the recognition axis; public checkout lacks a complete recognizer training recipe.'),
 dict(key='edwardsson2026', title='A 9M-parameter Mandarin pronunciation tutor', authors=['Simon Edwardsson'], year=2026, venue='Personal technical blog, January 31', url='https://simedw.com/2026/01/31/ear-pronunication-via-ctc/', source_type='technical_blog', claim='The article describes compact Conformer-CTC pronunciation assessment with Pinyin-tone targets and browser inference.', location='Architecture, Tokenisation, Training and Honey I shrank the model sections', caveat='Informal report, not peer-reviewed; pronunciation token/tone scores do not establish English atypical-speech WER or causal streaming latency.'),
 dict(key='sapc2website', title='Speech Accessibility Project Challenge 2: task and evaluation specification', authors=['{SAPC2 Organizers}'], year=2026, venue='Official challenge website and reference scoring software', url='https://xiuwenz2.github.io/SAPC2-website/', source_type='benchmark_specification', claim='SAPC2 defines CPU streaming evaluation and the onset-based stable first-word latency and finalization protocol.', location='Track 2 description; pinned SAPC2 reference compute_latency.py and track2_reject_check.py at 43a5e5f074ae7793cc8cd96016048711ec94d9dc', caveat='The website is mutable; the exact pinned scoring code is authoritative for the local reported benchmark, not a hosted test score.'),
 dict(key='onnxruntime2026', title='Quantize ONNX models', authors=['{ONNX Runtime Developers}'], year=2026, venue='Official ONNX Runtime documentation', url='https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html', source_type='software_documentation', claim='ONNX Runtime supports dynamic/static quantization, calibration and debugging; quantization may change accuracy.', location='Dynamic Quantization, Static Quantization and Quantization Debugging sections', caveat='Model-size reduction is not guaranteed latency reduction; no claim that quantization preserves this ASR model accuracy.'),
 dict(key='moonshinestreaming2026', title='Moonshine Streaming', authors=['{Hugging Face Transformers Contributors}'], year=2026, venue='Official Transformers model documentation', url='https://huggingface.co/docs/transformers/en/model_doc/moonshine_streaming', source_type='software_documentation', claim='Moonshine Streaming is documented as a separate model family with stateful streaming support.', location='Overview and MoonshineStreamingForConditionalGeneration API', caveat='Do not attribute this newer streaming implementation or its latency claims to the original 2024 Moonshine Tiny checkpoint.'),
 dict(key='parakeet2025', title='Parakeet TDT 0.6B v3 model card', authors=['{NVIDIA}'], year=2025, venue='Hugging Face model card', url='https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3', source_type='model_card', claim='Parakeet TDT0.6B v3 uses a FastConformer encoder and token-and-duration transducer decoder.', location='Model-card Model Architecture section', caveat='This is the v3 checkpoint; initialization, tokenizer and evaluated revision must match the experiment. Chunked inference scripts do not establish CPU stable TTFT.'),
 dict(key='parakeetultra2026', title='Moondream Parakeet Ultra model card', authors=['{Moondream}'], year=2026, venue='Hugging Face model card', url='https://huggingface.co/moondream/parakeet-ultra', source_type='model_card', claim='Parakeet Ultra is a post-trained derivative of NVIDIA Parakeet TDT0.6B v3, retaining its tokenizer and adding a small VAD head.', location='Model-card introduction and Notes; VAD head on encoder subsampler', caveat='Ultra is a distinct checkpoint from NVIDIA v3. Its published Photon/GPU benchmark and VAD segmentation are not necessarily the runtime or segmentation used by our project.'),
 dict(key='glmasrnano2025', title='GLM-ASR-Nano-2512 model card', authors=['{Z.ai}'], year=2025, venue='Hugging Face model card', url='https://huggingface.co/zai-org/GLM-ASR-Nano-2512', source_type='model_card', claim='GLM-ASR-Nano-2512 is a publicly documented ASR checkpoint supporting multiple languages.', location='Official model-card introduction and usage', caveat='Primary implementation documentation only; a checkpoint evaluated zero-shot must not be described as a model trained by this project.'),
]


def escape(text):
    # bibtex accepts UTF-8 under modern engines; protect the title from case folding.
    return text.replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')


def main():
    records = json.loads((ROOT/'arxiv_metadata.json').read_text())
    for r in records:
        if r['verification'] != 'primary_metadata_verified':
            raise ValueError(r)
        r['claim'],r['location'],r['caveat']=CLAIMS[r['key']]
        if r['key']=='zheng2025sap':
            r.update(doi='10.21437/Interspeech.2025-566',pages='3269--3273',publisher_url='https://www.isca-archive.org/interspeech_2025/zheng25_interspeech.html')
            r['authors']=[a.replace('Han, Kyu','Han, Kyu J.') for a in r['authors']]
    records += SPECIAL
    source_by_arxiv={d.get('arxiv_id'):d for d in map(json.loads,(PRIOR/'sources.jsonl').read_text().splitlines()) if d.get('arxiv_id')}
    for r in records:
        r.setdefault('verification','primary_page_or_local_source_checked')
        r.setdefault('verified_utc','2026-10-18')
        r['scope']='Targeted primary-source claim verification, not a new complete systematic review'
        if r.get('arxiv') in source_by_arxiv:
            old=source_by_arxiv[r['arxiv']]
            r['reused_prior_source_id']=old['paper_id']
            if old.get('local_pdf'):
                p=PRIOR.parent.parent/old['local_pdf']
                if p.is_file():
                    sha=hashlib.sha256(p.read_bytes()).hexdigest()
                    r['prior_pdf_path']=str(p);r['prior_pdf_sha256']=sha
                    r['prior_recorded_pdf_sha_matches']=sha==old.get('pdf_sha256')
        note=ROOT/'outputs/literature/papers'/f"{r['key']}.md"
        note.write_text(f"# {r['title']}\n\nCitation: {', '.join(r['authors'])} ({r['year']}). {r['venue']}.\n\nPrimary source: {r['url']}\n\nStable ID: {r.get('arxiv',r.get('doi',r['url']))}\n\n## Problem and method\n\n{r['claim']}\n\n## Assumptions, datasets, metrics and limitations\n\n{r['caveat']}\n\n## Evidence used and quantitative scope\n\nSupporting location: {r['location']}. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.\n\n## Reproducibility and relation to the present study\n\nVerification: {r['verification']}. Source type: {r['source_type']}. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.\n\n## Open question\n\nDoes the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.\n")
    (ROOT/'outputs/literature/sources.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    (ROOT/'outputs/literature/papers/index.json').write_text(json.dumps({r['key']:{'note':f"{r['key']}.md",'verification':r['verification'],'independent_per_paper_subagent':False} for r in records},indent=2))
    with (ROOT/'outputs/literature/claims.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['claim','source_id','url','supporting_location','confidence','caveat']);w.writeheader()
        for r in records:w.writerow({'claim':r['claim'],'source_id':r['key'],'url':r['url'],'supporting_location':r['location'],'confidence':'primary source; limited to stated claim','caveat':r['caveat']})
    bib=[]
    for r in records:
        typ='inproceedings' if r['source_type']=='research_paper' and r['venue'] not in ('arXiv preprint','Language Resources and Evaluation') else 'article' if r['venue']=='Language Resources and Evaluation' else 'misc'
        fields={'title':'{'+escape(r['title'])+'}','author':' and '.join(r['authors']),'year':str(r['year']),'url':r['url']}
        if typ=='inproceedings':fields['booktitle']=r['venue']
        elif typ=='article':fields['journal']=r['venue']
        else:fields['howpublished']=r['venue']
        for k in ['doi','pages']:
            if r.get(k):fields[k]=r[k]
        if r.get('arxiv'):fields.update(eprint=r['arxiv'],archivePrefix='arXiv')
        if r['source_type']!='research_paper':fields['note']='Primary implementation or task documentation; accessed 2026-10-18'
        bib.append('@'+typ+'{'+r['key']+',\n'+',\n'.join('  '+k+' = {'+v+'}' for k,v in fields.items())+'\n}\n')
    (ROOT/'references.bib').write_text('\n'.join(bib))
    print({'sources':len(records),'bib':str(ROOT/'references.bib')})


if __name__=='__main__':main()

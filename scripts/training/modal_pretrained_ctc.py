"""Pretrained cache-aware FastConformer CTC accuracy safeguard for the $30 run."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
ROOT = Path('/runs/experiments/compact_ctc_20261016_v1/pretrained_medium')
MODEL_ID = 'nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms'
app = modal.App('sapc2-pretrained-streaming-ctc')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source}
teacher_volumes = {**volumes, '/model': modal.Volume.from_name('sapc2-cohere-transcribe-model', create_if_missing=False)}
teacher_image = (modal.Image.debian_slim(python_version='3.12')
    .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'transformers==5.16.1',
                    'safetensors==0.8.0', 'accelerate==1.14.0', 'numpy==2.2.6',
                    'librosa==0.11.0', 'soundfile==0.13.1', 'scipy==1.17.1',
                    'huggingface-hub==1.28.0', 'sentencepiece==0.2.1', 'protobuf==6.33.5',
                    'nvidia-ml-py==13.580.82')
    .env({'PYTHONPATH': '/app', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'}))
for filename in ('compact_ctc.py', 'compact_ctc_worker.py', 'moonshine_refinement_utils.py',
                 'cohere_lora_worker.py', 'cohere_transcribe_worker.py'):
    teacher_image = teacher_image.add_local_file(HERE / 'scripts/training' / filename, '/app/' + filename)
teacher_image = (teacher_image
    .add_local_file(HERE / 'scripts/training/pretrained_teacher_worker.py', '/app/pretrained_teacher_worker.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
    .add_local_file(HERE / 'submissions/track1/cohere_full/cohere_decoding.py', '/app/cohere_decoding.py'))
base_image = (modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1', 'sox', 'git', 'build-essential')
    .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'torchvision==0.24.1',
                    'nemo_toolkit[asr]==2.7.0', 'numpy==2.2.6',
                    'transformers==4.57.6', 'protobuf==5.29.5', 'nvidia-ml-py==13.580.82')
    .env({'PYTHONPATH': '/app', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'}))
export_image = (base_image.uv_pip_install('onnxruntime==1.23.2')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/onnx_model.py', '/app/pretrained_onnx_model.py')
    .add_local_file(HERE / 'scripts/evaluation/pretrained_ctc_onnx.py', '/app/pretrained_ctc_onnx.py')
    .add_local_file(HERE / 'scripts/training/pretrained_ctc_stream.py', '/app/pretrained_ctc_stream.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py'))
image = (base_image
    .add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
    .add_local_file(HERE / 'scripts/training/pretrained_ctc_worker.py', '/app/pretrained_ctc_worker.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc.py', '/app/compact_ctc.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc_worker.py', '/app/compact_ctc_worker.py')
    .add_local_file(HERE / 'scripts/training/moonshine_refinement_utils.py', '/app/moonshine_refinement_utils.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
    .add_local_file(HERE / 'scripts/training/pretrained_ctc_stream.py', '/app/pretrained_ctc_stream.py'))
score_image = (base_image.uv_pip_install('onnxruntime==1.23.2')
    .run_commands('git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
                  'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
                  'make -C /opt/SCTK config > /tmp/sctk.log 2>&1',
                  'make -C /opt/SCTK -j4 all >> /tmp/sctk.log 2>&1',
                  'make -C /opt/SCTK install >> /tmp/sctk.log 2>&1')
    .env({'PYTHONPATH': '/app:/app/SAPC-template/utils', 'CUDA_VISIBLE_DEVICES': ''})
    .add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
    .add_local_file(HERE / 'SAPC-template/track2_starting_kit/local_decode.py', '/app/track2_decode.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc.py', '/app/compact_ctc.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc_worker.py', '/app/compact_ctc_worker.py')
    .add_local_file(HERE / 'scripts/training/moonshine_refinement_utils.py', '/app/moonshine_refinement_utils.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
    .add_local_file(HERE / 'scripts/training/pretrained_ctc_stream.py', '/app/pretrained_ctc_stream.py'))
score_image = (score_image
    .add_local_file(HERE / 'scripts/evaluation/pretrained_ctc_cpu_worker.py', '/app/pretrained_ctc_cpu_worker.py')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/model.py', '/app/pretrained_submission_model.py')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/setup.sh', '/app/pretrained_setup.sh')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/README.md', '/app/pretrained_README.md'))
optimized_score_image = (score_image
    .add_local_file(HERE / 'scripts/evaluation/pretrained_ctc_onnx.py', '/app/pretrained_ctc_onnx.py')
    .add_local_file(HERE / 'scripts/evaluation/pretrained_ctc_cpu_optimize.py', '/app/pretrained_ctc_cpu_optimize.py')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/onnx_model.py', '/app/pretrained_onnx_model.py'))


@app.function(image=image, cpu=8, memory=32768, timeout=1800, volumes=volumes)
def stage():
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from nemo.collections.asr.models import ASRModel
    from omegaconf import OmegaConf
    from compact_ctc_worker import sha, write_json
    import shutil
    ROOT.mkdir(parents=True, exist_ok=True)
    marker = ROOT / 'stage.json'
    if marker.exists():
        return json.loads(marker.read_text())
    info = HfApi().model_info(MODEL_ID)
    files = [r.rfilename for r in info.siblings if r.rfilename.endswith('.nemo')]
    if len(files) != 1:
        raise RuntimeError('Expected one official .nemo checkpoint')
    downloaded = hf_hub_download(MODEL_ID, files[0], revision=info.sha)
    target = ROOT / 'base.nemo'
    shutil.copy2(downloaded, target)
    model = ASRModel.restore_from(str(target), map_location=torch.device('cpu')).eval()
    model.change_decoding_strategy(decoder_type='ctc')
    model.encoder.setup_streaming_params()
    report = {'model_id': MODEL_ID, 'revision': info.sha, 'weights_sha256': sha(target),
              'parameters': sum(p.numel() for p in model.parameters()),
              'encoder_parameters': sum(p.numel() for p in model.encoder.parameters()),
              'preprocessor': OmegaConf.to_container(model.cfg.preprocessor, resolve=True),
              'encoder': OmegaConf.to_container(model.cfg.encoder, resolve=True),
              'streaming': vars(model.encoder.streaming_cfg),
              'ctc_classes': model.ctc_decoder.num_classes_with_blank,
              'device': str(model.device), 'scope': 'CPU model/dependency preflight; no GPU allocation'}
    write_json(marker, report); runs.commit()
    return report


@app.function(image=image, cpu=8, memory=32768, timeout=1800, volumes=volumes)
def convert():
    import torch
    from copy import deepcopy
    from nemo.collections.asr.models import ASRModel, EncDecCTCModelBPE
    from omegaconf import OmegaConf
    from compact_ctc_worker import sha, write_json
    marker = ROOT / 'ctc_stage.json'
    if marker.exists():
        return json.loads(marker.read_text())
    model = ASRModel.restore_from(str(ROOT / 'base.nemo'), map_location=torch.device('cpu')).eval()
    config = deepcopy(OmegaConf.to_container(model.cfg))
    config['ctc_reduction'] = config['aux_ctc']['ctc_reduction']
    config['decoder'] = config['aux_ctc']['decoder']
    for key in ('compute_eval_loss', 'model_defaults', 'joint', 'decoding', 'aux_ctc',
                'loss', 'labels', 'target', 'nemo_version'):
        config.pop(key, None)
    ctc = EncDecCTCModelBPE.restore_from(str(ROOT / 'base.nemo'), map_location=torch.device('cpu'),
                 override_config_path=OmegaConf.create(config), strict=False).eval()
    ctc.decoder.load_state_dict(model.ctc_decoder.state_dict())
    for key, tensor in ctc.encoder.state_dict().items():
        torch.testing.assert_close(tensor, model.encoder.state_dict()[key], rtol=0, atol=0)
    ctc.save_to(str(ROOT / 'base_ctc.nemo'))
    report = {'pure_ctc_parameters': sum(p.numel() for p in ctc.parameters()),
              'weights_sha256': sha(ROOT / 'base_ctc.nemo'), 'encoder_exactly_preserved': True,
              'native_context': list(ctc.encoder.att_context_size),
              'note': 'Despite the 80ms model name the serialized context is [70,13]; baseline and adaptation explicitly test/train [70,0] and [70,1]'}
    write_json(marker, report); runs.commit()
    return report


@app.function(image=score_image, cpu=8, memory=32768, timeout=3600, volumes=volumes)
def baseline(limit: int = 100):
    import csv
    import os
    import subprocess
    import sys
    import time
    import torch
    import numpy as np
    from nemo.collections.asr.models import ASRModel
    import glm_asr_nano_dev_worker as official
    from compact_ctc_worker import read_audio, write_json
    from pretrained_ctc_stream import StreamingCTC
    torch.set_num_threads(4)
    base = ASRModel.restore_from(str(ROOT / 'base_ctc.nemo'), map_location=torch.device('cpu')).eval()
    rows = official.manifest_rows(limit)
    reports = {}
    for context in (0, 1):
        model = StreamingCTC(base, right_context=context)
        # Check the incremental STFT against the checkpoint's complete frontend.
        audio = read_audio(rows[0]).numpy()
        saved = model._drain
        model._drain = lambda final: ''
        for start in range(0, len(audio), 733):
            model.accept_chunk(audio[start:start + 733])
        model.input_finished()
        with torch.inference_mode():
            expected, length = base.preprocessor(input_signal=torch.from_numpy(audio)[None],
                                                 length=torch.tensor([len(audio)]))
        torch.testing.assert_close(model.feature_buffer, expected[:, :, :int(length[0])], atol=2e-5, rtol=2e-5)
        model._drain = saved
        out = ROOT / f'baseline_ctx{context}'
        out.mkdir(parents=True, exist_ok=True)
        predictions, times = [], []
        for row in rows:
            model.reset()
            data = read_audio(row).numpy()
            begin = time.monotonic()
            for start in range(0, len(data), 1600):
                model.accept_chunk(data[start:start + 1600])
            text = model.input_finished()
            times.append(time.monotonic() - begin)
            predictions.append(text)
        with (out / 'predictions.csv').open('w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(['id', 'raw_hypos'])
            writer.writerows((r['id'], text) for r, text in zip(rows, predictions))
        with (out / 'manifest.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        for number, column in ((1, 'norm_text_with_disfluency'), (2, 'norm_text_without_disfluency')):
            (out / f'ref{number}.baseline.norm.trn').write_text(''.join(
                f"{r[column]} (utt{i:06d})\n" for i, r in enumerate(rows, 1)))
        env = dict(os.environ, PATH='/opt/SCTK/bin:' + os.environ.get('PATH', ''))
        subprocess.run([sys.executable, '/app/SAPC-template/utils/evaluate.py', '--split', 'baseline',
                        '--hyp-csv', str(out / 'predictions.csv'), '--manifest-csv', str(out / 'manifest.csv'),
                        '--ref-dir', str(out), '--eval-dir', str(out / 'sclite'),
                        '--out-json', str(out / 'metrics.json')], env=env, check=True)
        report = {'context': [70, context], 'cpu_threads': 4, 'records': len(rows),
                  'official': json.loads((out / 'metrics.json').read_text()),
                  'compute_rtf': sum(times) / sum(float(r['duration']) for r in rows),
                  'feature_stream_parity': True, 'empty': sum(not p for p in predictions),
                  'scope': 'True 100ms-input CPU streaming on fixed Dev sample; not full Dev'}
        write_json(out / 'report.json', report); runs.commit()
        reports[str(context)] = report
    return reports


@app.function(image=image, cpu=(8, 8), memory=(32768, 32768), timeout=1800, volumes=volumes)
def preflight():
    import torch
    import glm_asr_nano_dev_worker as official
    from pretrained_ctc_worker import load, prepare
    from pretrained_ctc_stream import StreamingCTC
    from compact_ctc_worker import read_audio, write_json
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
    torch.set_num_threads(4)
    model = load()
    results = []
    def decode(logits):
        blank = model.decoder.num_classes_with_blank - 1
        previous, ids = blank, []
        for token in logits.argmax(-1).tolist():
            if token != blank and token != previous:
                ids.append(token)
            previous = token
        return model.tokenizer.ids_to_text(ids)
    with torch.inference_mode():
        for context in (0, 1, 13):
            for row in official.manifest_rows(3):
                streaming = StreamingCTC(model, context)
                wave = read_audio(row)
                logits, lengths, _ = model(input_signal=wave[None], input_signal_length=torch.tensor([len(wave)]))
                full = decode(logits[0, :int(lengths[0])])
                for i in range(0, len(wave), 1600):
                    streaming.accept_chunk(wave[i:i+1600].numpy())
                ours = streaming.input_finished()
                buffer = CacheAwareStreamingAudioBuffer(model)
                buffer.append_audio(wave.numpy())
                cache = model.encoder.get_initial_cache_state(batch_size=1, device=model.device)
                all_logits = []
                for i, (features, lengths) in enumerate(buffer):
                    encoded, encoded_len, *cache = model.encoder.cache_aware_stream_step(
                        processed_signal=features, processed_signal_length=lengths,
                        cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
                        keep_all_outputs=buffer.is_buffer_empty(),
                        drop_extra_pre_encoded=0 if i == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded)
                    all_logits.append(model.decoder(encoder_output=encoded)[0, :int(encoded_len[0])])
                native = decode(torch.cat(all_logits))
                result = {'id': row['id'], 'context': context, 'full': full, 'ours': ours, 'native': native,
                          'reference': row['norm_text_with_disfluency'], 'config': vars(model.encoder.streaming_cfg)}
                results.append(result)
                print(json.dumps(result), flush=True)
    report = {'decoding': results, 'data': prepare()}
    write_json(ROOT / 'preflight.json', report); runs.commit()
    return report


@app.function(image=image, cpu=(8, 8), memory=(32768, 32768), timeout=1800, volumes=volumes)
def prepare_targets():
    from compact_ctc_worker import read_rows, sha, write_json, teacher_identity, TEACHER_SHA
    from pretrained_ctc_worker import prepare, prepare_teacher_targets
    runs.reload()
    prepare()
    data = ROOT / 'data'
    target = data / 'teacher'
    target.mkdir(exist_ok=True)
    path = target / 'predictions.jsonl'
    if not path.exists():
        source_teacher = ROOT.parent / 'comparison_4h/data/teacher'
        provenance = json.loads((source_teacher / 'progress.json').read_text())
        source_predictions = source_teacher / 'predictions.jsonl'
        if provenance['identity']['weights_sha256'] != TEACHER_SHA or sha(source_predictions) != provenance['prediction_sha256']:
            raise ValueError('Existing Cohere predictions failed provenance verification')
        ids = {r['id'] for r in read_rows(data / 'train.jsonl')}
        rows = [r for r in read_rows(source_predictions) if r['id'] in ids]
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        identity = teacher_identity(data / 'train.jsonl', ROOT.parent.parent / 'cohere_lora_20261014_v1/merged/epoch_03')
        write_json(target / 'identity.json', identity)
        write_json(target / 'progress.json', {'identity': identity, 'prediction_sha256': sha(path),
                   'completed': len(rows), 'required': len(ids), 'complete': False,
                   'seed_source_sha256': sha(source_predictions)})
    result = prepare_teacher_targets()
    runs.commit()
    return result


@app.function(image=teacher_image, gpu='L40S', cpu=(8, 8), memory=(32768, 32768),
              timeout=3600, scaledown_window=5, volumes=teacher_volumes, max_containers=1)
def expand_teacher():
    from pretrained_teacher_worker import run
    runs.reload()
    marker = ROOT / 'teacher_expansion.json'
    if marker.exists():
        return json.loads(marker.read_text())
    result = run(ROOT / 'data/train.jsonl', ROOT / 'data/teacher',
                 ROOT.parent.parent / 'cohere_lora_20261014_v1/merged/epoch_03', runs.commit, seconds=3150)
    marker.write_text(json.dumps(result) + '\n'); runs.commit()
    return result


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(49152, 49152),
              timeout=7200, scaledown_window=5, volumes=volumes, max_containers=1)
def train(smoke: bool = False):
    import sys
    sys.path.insert(0, '/app/SAPC-template/utils')
    from pretrained_ctc_worker import fit
    runs.reload()
    return fit(runs.commit, seconds=600 if smoke else 6000, smoke=smoke)


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(49152, 49152),
              timeout=900, scaledown_window=5, volumes=volumes, max_containers=1)
def smoke_train():
    import sys
    sys.path.insert(0, '/app/SAPC-template/utils')
    from pretrained_ctc_worker import fit
    runs.reload()
    return fit(runs.commit, seconds=600, smoke=True)


@app.function(image=image, gpu='L40S', cpu=(8, 8), memory=(49152, 49152),
              timeout=600, scaledown_window=5, volumes=volumes, max_containers=1)
def benchmark_train():
    from pretrained_ctc_worker import benchmark
    runs.reload()
    return benchmark(runs.commit)


@app.function(image=image, cpu=(8, 8), memory=(32768, 32768), timeout=3600, volumes=volumes, max_containers=1)
def prepare_features():
    from pretrained_ctc_worker import cache_features
    runs.reload()
    return cache_features(runs.commit)


@app.function(image=export_image, cpu=(4, 4), memory=(16384, 16384), timeout=1200, volumes=volumes)
def export_smoke(quantize: bool = False):
    from pretrained_ctc_onnx import smoke
    runs.reload()
    result = smoke(ROOT / 'base_ctc.nemo', ROOT / 'onnx_preflight', quantize=quantize)
    (ROOT / 'onnx_preflight/report.json').write_text(json.dumps(result, indent=2) + '\n')
    runs.commit()
    return result


@app.function(image=export_image, cpu=(4, 4), memory=(16384, 16384), timeout=1200, volumes=volumes)
def lite_smoke():
    from pretrained_ctc_onnx import lite_smoke as check
    runs.reload()
    result = check(ROOT/'base_ctc.nemo',ROOT/'onnx_lite_preflight')
    runs.commit()
    return result


@app.function(image=score_image, cpu=(8, 8), memory=(32768, 32768), timeout=7200, volumes=volumes)
def evaluate():
    from pretrained_ctc_cpu_worker import evaluate as run_evaluation
    runs.reload()
    return run_evaluation(runs.commit)


@app.function(image=optimized_score_image, cpu=(4, 4), memory=(16384, 16384), timeout=7200,
              volumes=volumes, max_containers=1)
def optimize_cpu():
    from pretrained_ctc_cpu_optimize import optimize
    runs.reload()
    return optimize(runs.commit)


@app.function(image=modal.Image.debian_slim(python_version='3.12'), cpu=.25, memory=512,
              timeout=21600, volumes={'/runs': runs}, max_containers=1)
def pipeline():
    import time
    runs.reload()
    marker = ROOT / 'pipeline.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        # One recovery for the known deployment dependency mismatch. Refuse
        # any restart once teacher expansion or student training has completed.
        if (ROOT / 'pipeline_deployment_failure.json').exists() or 'teacher' in previous or (ROOT / 'training/config.json').exists():
            raise RuntimeError('This budgeted pipeline has already started; inspect its saved state before any retry')
        marker.replace(ROOT / 'pipeline_deployment_failure.json')
    smoke = json.loads((ROOT / 'smoke/progress.json').read_text())
    if not smoke['training_complete'] or smoke['step'] != 4:
        raise ValueError('GPU integration pilot has not passed')
    benchmark = json.loads((ROOT / 'gpu_benchmark.json').read_text())
    if not any(r['teacher_targets_used'] for r in benchmark['candidates']):
        raise ValueError('Auxiliary Cohere loss has not been exercised')
    state = {'started_unix': time.time(), 'budget_usd': 30, 'prior_experiment_reserve_usd': 10,
             'new_compute_reserve_usd': 18, 'unallocated_reserve_usd': 2,
             'resource_caps': {'teacher_gpu_seconds': 3600, 'train_gpu_seconds': 14400,
                               'cpu_evaluation_seconds': 7200},
             'pricing_usd_hour': {'L40S': 1.9512, 'physical_cpu_core': .04716, 'ram_gib': .007992},
             'budget_note': 'Conservative resource/time estimate, not an invoice. No automatic GPU continuations.',
             'phase': 'teacher'}
    def save():
        marker.write_text(json.dumps(state, indent=2) + '\n'); runs.commit()
    save()
    try:
        feature_call = prepare_features.spawn()
        state['teacher'] = expand_teacher.remote()
        state['features'] = feature_call.get()
        runs.reload(); state['phase'] = 'gpu_benchmark'; save()
        state['gpu_benchmark'] = benchmark_train.remote()
        runs.reload(); state['phase'] = 'targets'; save()
        state['targets'] = prepare_targets.remote()
        runs.reload(); state['phase'] = 'training'; save()
        state['training'] = train.remote()
        runs.reload(); state['phase'] = 'cpu_evaluation'; save()
        state['evaluation'] = evaluate.remote()
        runs.reload(); state['phase'] = 'complete'; state['finished_unix'] = time.time(); save()
    except Exception as error:
        state['phase'] = 'failed'; state['error'] = repr(error); save()
        raise
    return state


@app.function(image=modal.Image.debian_slim(python_version='3.12'), cpu=.25, memory=512,
              timeout=25200, volumes={'/runs': runs}, max_containers=1)
def resume_training():
    """Resume after the completed teacher pass, without scheduling another one."""
    import time
    runs.reload()
    marker = ROOT / 'training_launch_20261017.json'
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['phase'] != 'waiting_for_cpu_preparation' or (ROOT / 'training/config.json').exists():
            raise RuntimeError('Training already launched; inspect saved progress instead of spending twice')
        archive = ROOT / 'training_launch_before_dual_model_budget.json'
        if archive.exists():
            raise RuntimeError('Preparation-only recovery already used')
        marker.replace(archive)
    state = {'phase': 'waiting_for_cpu_preparation', 'started_unix': time.time(),
             'budget_usd': 30, 'prior_work_reserve_usd': 10,
             'remaining_work_ceiling_estimate_usd': 8, 'small_model_reserve_usd': 10,
             'teacher': 'Reuse completed 259522-record Cohere pass; no teacher GPU allocation',
             'resource_caps': {'benchmark_gpu_seconds': 600, 'training_gpu_seconds': 7200,
                               'cpu_evaluation_seconds': 7200},
             'automatic_gpu_continuations': False}
    state['batching'] = 'Indra-inspired bounded duration ratios with globally shuffled batches'
    def save():
        marker.write_text(json.dumps(state, indent=2) + '\n'); runs.commit()
    save()
    try:
        deadline = time.monotonic() + 3700
        while True:
            runs.reload()
            feature_ready = (ROOT / 'features_batched/complete.json').exists()
            report = ROOT / 'data/teacher/targets_report.json'
            teacher = ROOT / 'teacher_expansion.json'
            targets_ready = report.exists() and teacher.exists() and json.loads(report.read_text())['source_prediction_sha256'] == json.loads(teacher.read_text())['prediction_sha256']
            if feature_ready and targets_ready:
                break
            if time.monotonic() > deadline:
                raise TimeoutError('CPU preparation did not complete; no training GPU allocated')
            time.sleep(10)
        state['phase'] = 'gpu_batch_benchmark'; save()
        state['benchmark'] = benchmark_train.remote()
        if state['benchmark'].get('selected') is None:
            raise RuntimeError('No efficient GPU batch selected; main training not launched')
        runs.reload(); state['phase'] = 'training'; save()
        state['training'] = train.remote()
        runs.reload(); state['phase'] = 'cpu_streaming_evaluation'; save()
        state['evaluation'] = evaluate.remote()
        runs.reload(); state['phase'] = 'complete'; state['finished_unix'] = time.time(); save()
    except Exception as error:
        state['phase'] = 'failed'; state['error'] = repr(error); save()
        raise
    return state


@app.function(image=modal.Image.debian_slim(python_version='3.12'), cpu=.25, memory=512,
              timeout=120, volumes={'/runs': runs})
def status():
    runs.reload()
    result = {}
    for name in ('pipeline.json', 'training_launch_20261017.json', 'data/teacher/live.json', 'data/teacher/targets_report.json',
                 'features_batched/progress.json', 'gpu_benchmark.json', 'training/progress.json',
                 'training/best.json', 'training/export.json', 'evaluation/report.json'):
        path = ROOT / name
        if path.exists():
            value = json.loads(path.read_text())
            if name in ('pipeline.json', 'training_launch_20261017.json'):
                value = {k: v for k, v in value.items() if k not in ('teacher', 'features', 'training', 'evaluation')}
            result[name] = value
    return result


@app.local_entrypoint()
def main(action: str = 'stage'):
    if action == 'stage':
        result = stage.remote()
    elif action == 'convert':
        result = convert.remote()
    elif action == 'baseline':
        result = baseline.remote()
    elif action == 'preflight':
        result = preflight.remote()
    elif action == 'prepare-targets':
        result = prepare_targets.remote()
    elif action == 'smoke':
        result = smoke_train.remote()
    elif action == 'benchmark':
        result = benchmark_train.remote()
    elif action == 'features':
        result = prepare_features.remote()
    elif action == 'expand-teacher':
        result = expand_teacher.remote()
    elif action == 'launch':
        result = pipeline.remote()
    elif action == 'resume-training':
        result = resume_training.remote()
    elif action == 'evaluate':
        result = evaluate.remote()
    elif action == 'optimize-cpu':
        result = optimize_cpu.remote()
    elif action == 'status':
        result = status.remote()
    elif action == 'export-smoke':
        result = export_smoke.remote()
    elif action == 'export-quant-smoke':
        result = export_smoke.remote(True)
    elif action == 'lite-smoke':
        result = lite_smoke.remote()
    else:
        raise ValueError('Choose stage, convert or baseline')
    output = HERE / 'artifacts/compact_ctc/pretrained_medium'
    output.mkdir(parents=True, exist_ok=True)
    (output / (action + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

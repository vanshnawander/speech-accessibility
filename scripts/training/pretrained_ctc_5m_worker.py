"""Budget-bounded native FastConformer compression from an adapted checkpoint.

Keep three pretrained blocks, the original causal subsampler and BPE decoder.
Human CTC + filtered Cohere CTC remain the supervised objective; a frozen native
CTC teacher supplies compatible frame distributions. No original run is edited.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import threading
import time

import torch
from torch import nn
from torch.nn import functional as F


BASE = Path('/runs/experiments/compact_ctc_20261016_v1')
SOURCE = BASE / 'pretrained_medium'
ROOT = BASE / 'pretrained_ctc_5m_v1'
KEPT = (0, 7, 15)
SEED = 20261018
HARD_SECONDS = 7200
FINAL_RESERVE = 180
MAX_EPOCHS = 32
PROBE_STEPS = 40
VARIANTS = {
    '5m': {'folder': 'pretrained_ctc_5m_v1', 'kept': (0, 7, 15),
           'min_parameters': 4_000_000, 'max_parameters': 6_500_000, 'hard_seconds': 7200},
    '2m': {'folder': 'pretrained_ctc_2m_v1', 'kept': (15,),
           'min_parameters': 1_500_000, 'max_parameters': 3_500_000, 'hard_seconds': 7200},
}


def variant_spec(variant='5m'):
    if variant not in VARIANTS:
        raise ValueError('Choose native compression variant 2m or 5m')
    spec = dict(VARIANTS[variant])
    spec['root'] = BASE / spec['folder']
    return spec


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.next')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def dependencies():
    sys.path.insert(0, str(Path(__file__).parent))
    sys.path.insert(0, '/app/SAPC-template/utils')
    import pretrained_ctc_worker as shared
    import glm_asr_nano_dev_worker as official
    return shared, official


def model_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def remap_encoder_state(state, kept=KEPT):
    if not kept or len(set(kept)) != len(kept) or any(not isinstance(i, int) or i < 0 for i in kept):
        raise ValueError('Expected distinct nonnegative encoder layer indices')
    mapping = {source: target for target, source in enumerate(kept)}
    found = set()
    output = {}
    for name, value in state.items():
        match = re.match(r'^encoder\.layers\.(\d+)\.(.+)$', name)
        if match:
            index = int(match[1])
            if index not in mapping:
                continue
            found.add(index)
            name = f'encoder.layers.{mapping[index]}.{match[2]}'
        output[name] = value
    if found != set(kept):
        raise ValueError('A selected pretrained encoder block is missing')
    return output


def soft_targets_loss(student_log_probs, teacher_log_probs, lengths, blank, temperature=2.):
    """Valid-frame KL with a floor for blanks; teacher targets are detached."""
    if student_log_probs.shape != teacher_log_probs.shape or student_log_probs.ndim != 3:
        raise ValueError('Native teacher/student vocabulary and frame shapes must agree')
    if temperature <= 0 or not 0 <= blank < student_log_probs.shape[-1]:
        raise ValueError('Invalid distillation temperature or blank index')
    if (lengths <= 0).any() or (lengths > student_log_probs.shape[1]).any():
        raise ValueError('Invalid acoustic output lengths')
    valid = torch.arange(student_log_probs.shape[1], device=lengths.device)[None] < lengths[:, None]
    # Select before softmax: invalid padding, even NaNs, cannot affect gradients.
    student = student_log_probs[valid].float()
    teacher = teacher_log_probs.detach()[valid].float()
    with torch.no_grad():
        weights = (1. - teacher.softmax(-1)[:, blank]).clamp_min(.05)
        target_log = (teacher / temperature).log_softmax(-1)
        target = target_log.exp()
    prediction = (student / temperature).log_softmax(-1)
    frame_kl = (target * (target_log - prediction)).sum(-1)
    return (frame_kl * weights).sum() / weights.sum() * temperature**2


def _native_logits(model, features, lengths):
    output, output_lengths, _ = model(processed_signal=features, processed_signal_length=lengths)
    return output, output_lengths


def _teacher_logits(teacher, features, lengths):
    teacher.eval().requires_grad_(False)
    teacher.encoder.set_default_att_context_size([70, 0])
    with torch.no_grad():
        return _native_logits(teacher, features, lengths)


def _provenance():
    shared, official = dependencies()
    progress = read_json(SOURCE / 'training/progress.json')
    exported = read_json(SOURCE / 'training/export.json')
    if progress.get('training_complete') is not True or progress['step'] != progress['max_updates']:
        raise RuntimeError('Adapted FastConformer baseline is incomplete; no GPU may be allocated')
    selected = SOURCE / 'training/selected.nemo'
    if sha(selected) != exported['selected_sha256'] or exported['step'] != progress['step']:
        raise ValueError('Finished native baseline export checksum/step differs')
    recipe = read_json(SOURCE / 'training/config.json')
    audit = read_json(SOURCE / 'data/audit.json')
    cache = read_json(SOURCE / 'features_batched/complete.json')
    cohere = read_json(SOURCE / 'data/teacher/targets_report.json')
    frozen = Path(__file__).with_name('baseline_main_pretrained_ctc_worker.py')
    checks = (
        (frozen, recipe['worker_sha256']),
        (SOURCE / 'data/audit.json', recipe['data_audit_sha256']),
        (SOURCE / 'base_ctc.nemo', recipe['base_sha256']),
        (SOURCE / 'base_ctc.nemo', cache['identity']['base_sha256']),
        (SOURCE / 'data/train.jsonl', audit['splits']['train']['sha256']),
        (SOURCE / 'data/train.jsonl', cache['identity']['train_sha256']),
        (SOURCE / 'data/train.jsonl', cohere['train_sha256']),
        (SOURCE / 'data/teacher/targets_report.json', recipe['teacher_report_sha256']),
        (SOURCE / 'data/teacher/targets.jsonl', cohere['targets_sha256']),
        (SOURCE / 'data/teacher/predictions.jsonl', cohere['source_prediction_sha256']),
    )
    for path, expected in checks:
        if sha(path) != expected:
            raise ValueError(f'Adapted model/data/Cohere provenance differs: {path}')
    if audit['train_dev_speaker_overlap'] != 0 or cache['records'] != audit['splits']['train']['records']:
        raise ValueError('Training corpus coverage or speaker separation differs')
    sources = ('pretrained_ctc_5m_worker.py', 'modal_pretrained_ctc_5m.py',
               'pretrained_ctc_worker.py', 'baseline_main_pretrained_ctc_worker.py',
               'pretrained_ctc_stream.py', 'compact_ctc.py', 'compact_ctc_worker.py',
               'moonshine_refinement_utils.py')
    return {'teacher_sha256': sha(selected), 'source_config_sha256': sha(SOURCE / 'training/config.json'),
            'source_export_sha256': sha(SOURCE / 'training/export.json'),
            'train_sha256': sha(SOURCE / 'data/train.jsonl'),
            'data_audit_sha256': sha(SOURCE / 'data/audit.json'),
            'feature_manifest_sha256': sha(SOURCE / 'features_batched/complete.json'),
            'cohere_report_sha256': sha(SOURCE / 'data/teacher/targets_report.json'),
            'policy': recipe['policy'], 'official_dev_sha256': official.sha256(official.SOURCE),
            'source_sha256': {name: sha(Path(__file__).with_name(name)) for name in sources}}


def _load_teacher():
    from nemo.collections.asr.models import EncDecCTCModelBPE
    teacher = EncDecCTCModelBPE.restore_from(str(SOURCE / 'training/selected.nemo'),
                                           map_location=torch.device('cpu')).eval().requires_grad_(False)
    teacher.encoder.set_default_att_context_size([70, 0])
    teacher.preprocessor.featurizer.dither = 0.
    teacher.preprocessor.featurizer.pad_to = 0
    if str(teacher.cfg.preprocessor.normalize).lower() not in ('na', 'none', 'false'):
        raise ValueError('The source frontend is not valid for bounded streaming')
    return teacher


def _make_student(teacher, spec=None):
    from nemo.collections.asr.models import EncDecCTCModelBPE
    from omegaconf import OmegaConf, open_dict
    spec = variant_spec() if spec is None else spec
    kept = spec['kept']
    if len(teacher.encoder.layers) != 16 or teacher.encoder.d_model != 256:
        raise ValueError('Expected the audited 16-block, width-256 native teacher')
    cfg = OmegaConf.create(OmegaConf.to_container(teacher.cfg, resolve=True))
    with open_dict(cfg):
        cfg.encoder.n_layers = len(kept)
        cfg.encoder.att_context_size = [[70, 0]]
        cfg.encoder.att_context_probs = [1.]
        cfg.encoder.use_pytorch_sdpa = True
    # restore_from handles tokenizer artifact paths inside the original .nemo.
    # Its provisional first-three-layer load is replaced by the strict mapping.
    student = EncDecCTCModelBPE.restore_from(str(SOURCE / 'training/selected.nemo'),
        map_location=torch.device('cpu'), override_config_path=cfg, strict=False)
    student.load_state_dict(remap_encoder_state(teacher.state_dict(), kept), strict=True)
    student.preprocessor.featurizer.dither = 0.
    student.preprocessor.featurizer.pad_to = 0
    student.encoder.set_default_att_context_size([70, 0])
    student.eval().requires_grad_(True)
    if len(student.encoder.layers) != len(kept) or student.encoder.n_layers != len(kept):
        raise ValueError('Native encoder/cache layer count was not rebuilt')
    if not spec['min_parameters'] <= model_parameters(student) <= spec['max_parameters']:
        raise ValueError(f'Unexpected compressed parameter count: {model_parameters(student)}')
    if student.decoder.num_classes_with_blank != teacher.decoder.num_classes_with_blank:
        raise ValueError('CTC vocabulary changed')
    if student.tokenizer.tokenizer.serialized_model_proto() != teacher.tokenizer.tokenizer.serialized_model_proto():
        raise ValueError('SentencePiece tokenizer changed')
    return student


def _rows(shared):
    rows = shared.read_rows(SOURCE / 'data/train.jsonl')
    accepted = {row['id']: row['tokens'] for row in shared.read_rows(SOURCE / 'data/teacher/targets.jsonl')}
    return [{**row, 'teacher_tokens': accepted.get(row['id'])} for row in rows]


def _ctc(shared, logits, lengths, rows, blank):
    loss = shared.loss_ctc(logits, lengths, [row['tokens'] for row in rows], blank)
    selected = [i for i, row in enumerate(rows) if row['teacher_tokens']]
    if selected:
        loss = loss + .2 * len(selected) / len(rows) * shared.loss_ctc(
            logits[selected], lengths[selected], [rows[i]['teacher_tokens'] for i in selected], blank)
    return loss


def _gradient_check(loss, model, name):
    gradients = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True, allow_unused=True)
    if not all(torch.isfinite(value).all() for value in gradients if value is not None):
        raise FloatingPointError(f'{name} gave nonfinite student gradients')
    if not any(torch.count_nonzero(value).item() for value in gradients if value is not None):
        raise FloatingPointError(f'{name} did not reach the student')
    return {'finite': True, 'nonzero': True}


def _cached_preflight_batch(rows, shared):
    ordered = sorted(rows, key=lambda row: (row['duration'], row['id']))
    candidates = [(i, row) for i, row in enumerate(ordered) if 1. <= float(row['duration']) <= 3.]
    if len(candidates) < 2:
        raise ValueError('Need two short complete training examples for CPU gradient integration')
    chosen = candidates[:2]
    manifest = read_json(SOURCE / 'features_batched/complete.json')
    values = {}
    for index in sorted({i // 1024 for i, _ in chosen}):
        shard = manifest['shards'][index]
        path = SOURCE / 'features_batched' / shard['path']
        if sha(path) != shard['sha256']:
            raise ValueError('Actual preflight feature shard checksum differs')
        loaded = torch.load(path, map_location='cpu', weights_only=True)
        for _, row in chosen:
            if row['id'] in loaded:
                values[row['id']] = loaded[row['id']].T.float()
        del loaded
    if len(values) != len(chosen):
        raise ValueError('Cached source ordering differs from the audited frontend cache')
    selected = [row for _, row in chosen]
    lengths = torch.tensor([len(values[row['id']]) for row in selected])
    features = torch.nn.utils.rnn.pad_sequence([values[row['id']] for row in selected], batch_first=True).transpose(1, 2)
    return selected, features, lengths


def _causal_check(model):
    model.eval()
    generator = torch.Generator().manual_seed(SEED)
    features = torch.randn(1, 80, 65, generator=generator) - 10.
    lengths = torch.tensor([65])
    with torch.no_grad():
        reference, valid = _native_logits(model, features, lengths)
        if int(valid[0]) != 9:
            raise ValueError('Native output time grid is not causal stride eight')
        for boundary in (0, 8, 16, 32, 56):
            changed = features.clone()
            changed[:, :, boundary + 1:] = torch.randn(changed[:, :, boundary + 1:].shape, generator=generator) * 3.
            output, output_lengths = _native_logits(model, changed, lengths)
            torch.testing.assert_close(output[:, :boundary // 8 + 1], reference[:, :boundary // 8 + 1],
                                       atol=2e-5, rtol=2e-5,
                                       msg='Native context0 uses future frames; GPU refused')
            if not torch.equal(valid, output_lengths):
                raise ValueError('Future perturbation changed the output time grid')
    return {'future_perturbation_cases': 5, 'output_stride_ms': 80, 'context': [70, 0]}


def preflight(commit=lambda: None, variant='5m', resume=False):
    if torch.cuda.is_available():
        raise RuntimeError('Compression preflight must be CPU only')
    spec = variant_spec(variant)
    root = spec['root']
    if (root / 'training/started.json').exists() and not resume:
        raise RuntimeError('Native branch already started; choose explicit resume for a new allocation')
    started = time.monotonic()
    provenance = _provenance()
    existing_config = root / 'training/config.json'
    existing_report = root / 'preflight.json'
    if existing_config.exists() or existing_report.exists():
        if not existing_config.exists() or not existing_report.exists():
            raise ValueError('Partial compression preflight exists; inspect it before retrying')
        prepared = read_json(existing_config)
        report = read_json(existing_report)
        if (report.get('passed') is not True or report['config_sha256'] != sha(existing_config) or
                any(prepared.get(key) != value for key, value in provenance.items()) or
                prepared.get('gpu_hard_seconds') != spec['hard_seconds'] or
                prepared.get('variant') != variant or
                prepared.get('kept_teacher_layers') != list(spec['kept']) or
                prepared.get('max_epochs') != MAX_EPOCHS or
                sha(root / 'training/initial.nemo') != prepared['initial_sha256'] or
                sha(root / 'training/initial_weights.pt') != prepared['initial_weights_sha256']):
            raise ValueError('Prepared CPU preflight or immutable source weights changed')
        # Never rewrite .nemo archives on a second CPU call: tar metadata may
        # change their bytes even when every model tensor is identical.
        if resume:
            if (root / 'training/latest.json').exists():
                recovered = validate_resume(root / 'training', sha(existing_config))
                shared, _ = dependencies()
                validate_data_cursor(recovered, _rows(shared), shared, prepared['policy'])
                report = {**report, 'resume_step': recovered['step'], 'resume_ready': True}
            else:
                # No committed training update exists yet. The immutable CPU
                # initial model is the recovery point for startup/probe failure.
                report = {**report, 'resume_step': 0, 'resume_ready': True,
                          'resume_from_initial': True}
        return {**report, 'cached': True}
    if resume:
        raise RuntimeError('No prepared native branch exists to resume')
    shared, official = dependencies()
    random.seed(SEED)
    torch.manual_seed(SEED)
    rows = _rows(shared)
    dev = official.manifest_rows()
    if {row['id'] for row in rows} & {row['id'] for row in dev}:
        raise ValueError('Official Dev IDs entered the training corpus')
    if {row['speaker'] for row in rows} & {row['speaker'] for row in dev}:
        raise ValueError('Official Dev speakers entered the training corpus')
    del dev
    teacher = _load_teacher()
    student = _make_student(teacher, spec)
    torch.set_num_threads(2)
    causal = {'teacher': _causal_check(teacher), 'student': _causal_check(student)}
    selected, features, lengths = _cached_preflight_batch(rows, shared)
    blank = student.decoder.num_classes_with_blank - 1
    teacher_logits, teacher_lengths = _teacher_logits(teacher, features, lengths)
    student.train()
    logits, output_lengths = _native_logits(student, features, lengths)
    if not torch.equal(output_lengths, teacher_lengths):
        raise ValueError('Native teacher/student lengths differ')
    supervised = _ctc(shared, logits, output_lengths, selected, blank)
    kd = soft_targets_loss(logits, teacher_logits, output_lengths, blank)
    gradients = {'ctc': _gradient_check(supervised, student, 'human/Cohere CTC'),
                 'soft_ctc_kd': _gradient_check(kd, student, 'native CTC KL')}
    (supervised + .1 * kd).backward()
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
    if any(parameter.grad is not None for parameter in teacher.parameters()):
        raise RuntimeError('Frozen native teacher received gradients')
    student.zero_grad(set_to_none=True)
    student.eval()
    folder = root / 'training'
    folder.mkdir(parents=True, exist_ok=True)
    student.save_to(str(folder / 'initial.nemo'))
    torch.save({'model': student.state_dict()}, folder / 'initial_weights.pt')
    # Check serialized native architecture and reachable streaming states.
    from nemo.collections.asr.models import EncDecCTCModelBPE
    restored = EncDecCTCModelBPE.restore_from(str(folder / 'initial.nemo'), map_location=torch.device('cpu')).eval()
    torch.set_num_threads(2)
    with torch.no_grad():
        first, first_lengths = _native_logits(student, features, lengths)
        second, second_lengths = _native_logits(restored, features, lengths)
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)
        if not torch.equal(first_lengths, second_lengths):
            raise ValueError('Serialized compressed output lengths changed')
        caches = [model.encoder.get_initial_cache_state(batch_size=1, device=torch.device('cpu'))
                  for model in (student, restored)]
        for index in range(3):
            cfg = student.encoder.streaming_cfg
            stage = 0 if index == 0 else 1
            count = cfg.chunk_size[stage] + cfg.pre_encode_cache_size[stage]
            values = torch.randn(1, 80, count)
            outputs = []
            for i, model in enumerate((student, restored)):
                encoded, encoded_lengths, *caches[i] = model.encoder.cache_aware_stream_step(
                    processed_signal=values, processed_signal_length=torch.tensor([count]),
                    cache_last_channel=caches[i][0], cache_last_time=caches[i][1],
                    cache_last_channel_len=caches[i][2], keep_all_outputs=True,
                    drop_extra_pre_encoded=0 if index == 0 else cfg.drop_extra_pre_encoded)
                outputs.append((encoded, encoded_lengths, *caches[i]))
            for original, actual in zip(*outputs):
                torch.testing.assert_close(original, actual, atol=1e-6, rtol=1e-6)
    sources = root / 'source_snapshot'
    sources.mkdir(exist_ok=True)
    for name in provenance['source_sha256']:
        shutil.copy2(Path(__file__).with_name(name), sources / name)
    config = {**provenance, 'version': 2, 'variant': variant, 'seed': SEED, 'kept_teacher_layers': list(spec['kept']),
              'parameters': model_parameters(student), 'teacher_parameters': model_parameters(teacher),
              'initial_sha256': sha(folder / 'initial.nemo'), 'initial_weights_sha256': sha(folder / 'initial_weights.pt'),
              'ctc_classes': blank + 1, 'blank': blank, 'context': [70, 0],
              'kd_weight': .1, 'kd_temperature': 2., 'kd_frame_weight': 'max(.05,1-Pteacher(blank)); normalized valid-frame sum',
              'cohere_weight': .2, 'max_epochs': MAX_EPOCHS, 'peak_lr': 2e-4, 'warmup': 200,
              'lr_floor': 1e-5, 'probe_updates': PROBE_STEPS, 'gpu_hard_seconds': spec['hard_seconds'],
              'checkpoint_every': 500, 'evaluate_every': 1000, 'stdout_every': 25,
              'automatic_gpu_continuations': False}
    marker = folder / 'config.json'
    if marker.exists() and read_json(marker) != config:
        raise ValueError('Prepared compressed branch identity changed; inspect before resetting it')
    write_json(marker, config)
    train_probe = sorted(rows, key=lambda row: hashlib.sha256(row['id'].encode()).digest())[:128]
    write_json(folder / 'train_probe.json', {'ids': [row['id'] for row in train_probe],
               'scope': 'TRAIN diagnostics only, never Dev or an independent accuracy claim'})
    report = {'passed': True, 'config_sha256': sha(marker), 'parameters': config['parameters'],
              'variant': variant, 'kept_teacher_layers': list(spec['kept']), 'causality': causal,
              'actual_train_ids': [row['id'] for row in selected], 'finite_gradients': gradients,
              'combined_loss': float((supervised + .1 * kd).detach()), 'grad_norm': float(norm),
              'native_restore_cache_parity_cases': 3, 'seconds': time.monotonic() - started,
              'teacher_frozen_eval': True, 'dev_in_training': False}
    write_json(root / 'preflight.json', report)
    print(json.dumps({'compression_preflight': report}), flush=True)
    commit()
    return report


def _groups(rows):
    groups, group = [], []
    for row in sorted(rows, key=lambda row: float(row['duration'])):
        if group and (len(group) >= 64 or (len(group) + 1) * float(row['duration']) > 512):
            groups.append(group)
            group = []
        group.append(row)
    if group:
        groups.append(group)
    return groups


def quick_metrics(model, rows, shared, train=False):
    """Same clipped dual-reference Dev metric; TRAIN has explicit human labels."""
    import editdistance
    from normalize_hyp import normalize_text
    was_training = model.training
    model.eval()
    model.encoder.set_default_att_context_size([70, 0])
    errors = [0, 0]
    denominator = [0, 0]
    empty = 0
    try:
        with torch.inference_mode(), ThreadPoolExecutor(16) as readers:
            for batch in _groups(rows):
                if train:
                    values, lengths = shared.load_wave_batch(batch)
                    features = values.cuda(non_blocking=True).float()
                    lengths = lengths.cuda()
                else:
                    audio = list(readers.map(shared.read_audio, batch))
                    lengths = torch.tensor([len(value) for value in audio], device='cuda')
                    values = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True).pin_memory().cuda(non_blocking=True)
                    features, lengths = model.preprocessor(input_signal=values, length=lengths)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, output_lengths = _native_logits(model, features, lengths)
                ids = logits.argmax(-1).cpu()
                for row, tokens, count in zip(batch, ids, output_lengths.tolist()):
                    blank = model.decoder.num_classes_with_blank - 1
                    previous = blank
                    collapsed = []
                    for token in tokens[:count].tolist():
                        if token != blank and token != previous:
                            collapsed.append(token)
                        previous = token
                    hypothesis = normalize_text(model.tokenizer.ids_to_text(collapsed))
                    empty += not hypothesis.strip()
                    refs = [row['text']] if train else [row['norm_text_with_disfluency'], row['norm_text_without_disfluency']]
                    for kind in (0, 1):
                        hyp = hypothesis.split() if kind == 0 else list(hypothesis)
                        options = []
                        for ref in refs:
                            ref = normalize_text(ref) if train else ref
                            target = ref.split() if kind == 0 else list(ref)
                            if target:
                                options.append((min(editdistance.eval(target, hyp), len(target)), len(target)))
                        error, total = min(options, key=lambda pair: pair[0] / pair[1])
                        errors[kind] += error
                        denominator[kind] += total
    finally:
        model.train(was_training)
    return {'wer': errors[0] / denominator[0], 'cer': errors[1] / denominator[1], 'empty': empty,
            'records': len(rows), 'context': [70, 0],
            'scope': 'TRAIN128 diagnostic' if train else 'Dev500 selection; final disjoint official CPU scoring required'}


def _save_native(model, target):
    # Every caller uses an immutable generation path. A same-generation write
    # signals a repeated execution, rather than overwriting model history.
    if target.exists():
        raise ValueError(f'Immutable native generation already exists: {target}')
    previous = model.training
    model.eval()
    model.save_to(str(target.with_suffix('.nemo.next')))
    target.with_suffix('.nemo.next').replace(target)
    model.train(previous)


def _plan_sha(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save_recovery(folder, model, optimizer, step, epoch, epoch_cursor, config_sha256,
                  plan, allocation_id, commit=lambda: None):
    """Immutable full training state, including the next data and LR positions."""
    import numpy as np
    folder = Path(folder)
    target = folder / f'checkpoint_{step:07d}_{allocation_id}.pt'
    if target.exists():
        raise ValueError('Immutable native checkpoint generation already exists')
    position = step - plan['start_step']
    if not 0 <= position <= plan['max_updates']:
        raise ValueError('Recovery scheduler position exceeds its fixed horizon')
    saved = {'version': 2, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'step': step, 'epoch': epoch, 'epoch_cursor': epoch_cursor, 'cursor': step,
             'config_sha256': config_sha256, 'plan': plan, 'plan_sha256': _plan_sha(plan),
             'scheduler': {'completed_updates': position, 'max_updates': plan['max_updates'],
                           'peak_lr': plan['peak_lr'], 'warmup': plan['warmup'], 'floor': plan['floor']},
             'torch_rng': torch.get_rng_state(),
             'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
             'allocation_id': allocation_id, 'automatic_resume': False}
    torch.save(saved, target.with_suffix('.pt.next'))
    target.with_suffix('.pt.next').replace(target)
    write_json(folder / 'latest.json', {'path': target.name, 'sha256': sha(target),
               'step': step, 'epoch': epoch, 'epoch_cursor': epoch_cursor,
               'config_sha256': config_sha256, 'plan_sha256': saved['plan_sha256']})
    commit()
    return target


def validate_resume(folder, config_sha256):
    folder = Path(folder)
    reference = read_json(folder / 'latest.json')
    path = folder / reference['path']
    if path.parent != folder or sha(path) != reference['sha256']:
        raise ValueError('Resumable checkpoint path or checksum differs')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    required = ('model', 'optimizer', 'step', 'epoch', 'epoch_cursor', 'cursor', 'plan',
                'scheduler', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng', 'config_sha256')
    if any(name not in saved for name in required) or saved.get('version') != 2:
        raise ValueError('Native checkpoint lacks complete optimizer/cursor/scheduler/RNG state')
    if saved['config_sha256'] != config_sha256 or reference['config_sha256'] != config_sha256:
        raise ValueError('Resumable checkpoint source/config identity changed')
    if (saved['step'] != reference['step'] or saved['cursor'] != saved['step'] or
            saved['epoch'] != reference['epoch'] or saved['epoch_cursor'] != reference['epoch_cursor'] or
            saved['epoch'] < 0 or saved['epoch_cursor'] < 0):
        raise ValueError('Resumable checkpoint data cursor differs')
    plan = saved['plan']
    position = saved['step'] - plan['start_step']
    expected = {'completed_updates': position, 'max_updates': plan['max_updates'],
                'peak_lr': plan['peak_lr'], 'warmup': plan['warmup'], 'floor': plan['floor']}
    if (saved['scheduler'] != expected or not 0 <= position <= plan['max_updates'] or
            saved['plan_sha256'] != _plan_sha(plan) or reference['plan_sha256'] != saved['plan_sha256']):
        raise ValueError('Resumable checkpoint scheduler identity/horizon differs')
    if (not saved['model'] or not saved['optimizer'].get('param_groups') or
            (saved['step'] > 0 and not saved['optimizer'].get('state'))):
        raise ValueError('Resumable checkpoint has no learned model/optimizer state')
    return saved


def load_resume_state(model, optimizer, saved, device='cpu'):
    import numpy as np
    device = torch.device(device)
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    for values in optimizer.state.values():
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                values[name] = value.to(device)
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    torch.set_rng_state(saved['torch_rng'])
    if device.type == 'cuda':
        if saved['cuda_rng'] is None:
            raise ValueError('GPU recovery is missing CUDA RNG states')
        torch.cuda.set_rng_state_all(saved['cuda_rng'])


def _batches(rows, shared, policy, epoch, epoch_cursor):
    batches = []
    for current_epoch in range(epoch, epoch + MAX_EPOCHS):
        planned = shared.update_plan(rows, SEED + current_epoch, **policy)
        begin = epoch_cursor if current_epoch == epoch else 0
        if not 0 <= begin < len(planned):
            raise ValueError('Saved epoch cursor is outside the deterministic batch plan')
        for cursor in range(begin, len(planned)):
            final = cursor + 1 == len(planned)
            batches.append({'indices': planned[cursor][0], 'epoch': current_epoch,
                            'cursor': cursor, 'next_epoch': current_epoch + 1 if final else current_epoch,
                            'next_cursor': 0 if final else cursor + 1})
    return batches


def validate_data_cursor(saved, rows, shared, policy):
    plan = saved['plan']
    batches = _batches(rows, shared, policy, plan['start_epoch'], plan['start_epoch_cursor'])
    relevant = batches[:plan['max_updates']]
    digest = hashlib.sha256(json.dumps(relevant).encode()).hexdigest()
    if len(relevant) != plan['max_updates'] or digest != plan['batches_sha256']:
        raise ValueError('Resumable deterministic batch-plan identity differs')
    position = saved['step'] - plan['start_step']
    expected = ((plan['start_epoch'], plan['start_epoch_cursor']) if position == 0 else
                (relevant[position - 1]['next_epoch'], relevant[position - 1]['next_cursor']))
    if (saved['epoch'], saved['epoch_cursor']) != expected:
        raise ValueError('Resumable epoch cursor does not match the scheduler/data position')



def _update(student, teacher, optimizer, batch, shared, blank, lr, inspect=False):
    before = time.monotonic()
    features, lengths = shared.load_wave_batch(batch)
    features = features.cuda(non_blocking=True).float()
    lengths = lengths.cuda()
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        targets, target_lengths = _teacher_logits(teacher, features, lengths)
        logits, output_lengths = _native_logits(student, features, lengths)
    if not torch.equal(output_lengths, target_lengths):
        raise ValueError('GPU native teacher/student output time grids differ')
    supervised = _ctc(shared, logits, output_lengths, batch, blank)
    kd = soft_targets_loss(logits, targets, output_lengths, blank)
    loss = supervised + .1 * kd
    checks = {}
    if inspect:
        checks = {'ctc': _gradient_check(supervised, student, 'GPU human/Cohere CTC'),
                  'soft_ctc_kd': _gradient_check(kd, student, 'GPU native CTC KL')}
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite compressed student loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    if any(parameter.grad is not None for parameter in teacher.parameters()):
        raise RuntimeError('Frozen teacher accumulated GPU gradients')
    duration = time.monotonic() - before
    return {'loss': float(loss.detach()), 'ctc': float(supervised.detach()), 'kd': float(kd.detach()),
            'grad_norm': float(norm), 'lr': lr, 'records': len(batch), 'update_seconds': duration,
            'audio_seconds_per_wall_second': sum(float(row['duration']) for row in batch) / duration,
            'gradient_checks': checks}


def fit(commit=lambda: None, started=None, deadline_unix=None, variant='5m',
        allocation_id='initial', resume=False):
    """Explicit allocations may resume full state; no allocation extends itself."""
    import numpy as np
    spec = variant_spec(variant)
    root = spec['root']
    if re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', allocation_id) is None:
        raise ValueError('Invalid native allocation identifier')
    started = time.monotonic() if started is None else started
    deadline = started + spec['hard_seconds']
    if deadline_unix is not None:
        deadline = min(deadline, time.monotonic() + deadline_unix - time.time())
    if not torch.cuda.is_available() or deadline <= time.monotonic() + FINAL_RESERVE:
        raise RuntimeError('An unexpired explicit GPU allocation is required')
    folder = root / 'training'
    config_path = folder / 'config.json'
    config = read_json(config_path)
    prerequisite = read_json(root / 'preflight.json')
    if prerequisite.get('passed') is not True or prerequisite['config_sha256'] != sha(config_path):
        raise ValueError('Actual-checkpoint CPU preflight is missing/stale')
    if config['variant'] != variant or config['gpu_hard_seconds'] != spec['hard_seconds']:
        raise ValueError('Prepared variant/budget differs')
    if any(config.get(key) != value for key, value in _provenance().items()):
        raise ValueError('Native baseline/data/source identity changed after CPU preflight')
    if sha(folder / 'initial.nemo') != config['initial_sha256'] or sha(folder / 'initial_weights.pt') != config['initial_weights_sha256']:
        raise ValueError('Prepared compressed weights changed')
    if (folder / 'started.json').exists() and not resume:
        raise RuntimeError('Branch already started; use an explicit new resume allocation')
    recovered = validate_resume(folder, sha(config_path)) if resume and (folder / 'latest.json').exists() else None
    allocations = root / 'allocations'
    allocations.mkdir(exist_ok=True)
    claim_path = allocations / f'{allocation_id}.json'
    with claim_path.open('x') as stream:
        json.dump({'variant': variant, 'allocation_id': allocation_id, 'resume': resume,
                   'started_unix': time.time(), 'deadline_unix': deadline_unix,
                   'hard_seconds': spec['hard_seconds'], 'config_sha256': sha(config_path),
                   'resume_step': recovered['step'] if recovered else 0, 'automatic_retry': False}, stream)
    if not (folder / 'started.json').exists():
        write_json(folder / 'started.json', {'allocation_id': allocation_id, 'unix': time.time()})
    if not resume:
        shutil.copy2(folder / 'initial.nemo', folder / 'selected.nemo')
        outcome = {'selected_sha256': sha(folder / 'selected.nemo'), 'step': 0,
                   'parameters': config['parameters'], 'variant': variant, 'teacher_sha256': config['teacher_sha256'],
                   'context': [70, 0], 'config_sha256': sha(config_path), 'automatic_gpu_continuations': False,
                   'selection': 'initial compressed checkpoint; updates/evaluation pending'}
        write_json(folder / 'export.json', outcome)
    else:
        outcome = read_json(folder / 'export.json')
        if sha(folder / 'selected.nemo') != outcome['selected_sha256']:
            raise ValueError('Existing best selected native checkpoint changed')
    commit()
    watchdog = threading.Timer(max(.01, deadline - time.monotonic() - 3), lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    step = recovered['step'] if recovered else 0
    epoch = recovered['epoch'] if recovered else 0
    epoch_cursor = recovered['epoch_cursor'] if recovered else 0
    try:
        from nemo.collections.asr.models import EncDecCTCModelBPE
        shared, official = dependencies()
        from moonshine_refinement_utils import learning_rate
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        teacher = _load_teacher().cuda()
        student = EncDecCTCModelBPE.restore_from(str(folder / 'initial.nemo'), map_location=torch.device('cpu')).cuda()
        student.preprocessor.featurizer.dither = 0.
        student.preprocessor.featurizer.pad_to = 0
        student.encoder.set_default_att_context_size([70, 0])
        student.requires_grad_(True)
        torch.set_num_threads(2)
        optimizer = torch.optim.AdamW(student.parameters(), lr=config['peak_lr'], betas=(.9, .98),
                                      weight_decay=.01, fused=True)
        if recovered:
            load_resume_state(student, optimizer, recovered, 'cuda')
        rows = _rows(shared)
        shared.load_feature_cache()
        probe_ids = set(read_json(folder / 'train_probe.json')['ids'])
        train_probe = [row for row in rows if row['id'] in probe_ids]
        if len(train_probe) != 128:
            raise ValueError('Pinned TRAIN128 diagnostic subset changed')
        dev = official.manifest_rows(500)
        before = time.monotonic()
        initial_dev = quick_metrics(student, dev, shared)
        initial_train = quick_metrics(student, train_probe, shared, train=True)
        evaluation_seconds = time.monotonic() - before
        best = outcome.get('best_quick_wer', initial_dev['wer'])
        outcome.setdefault('best_quick_wer', best)
        outcome.setdefault('initial_dev500', initial_dev)
        outcome.setdefault('initial_train128', initial_train)
        if not resume:
            write_json(folder / 'best.json', {'step': 0, 'quick_dev': {'0': initial_dev},
                       'weights_sha256': outcome['selected_sha256']})
        print(json.dumps({'variant': variant, 'allocation_id': allocation_id, 'resume': resume,
                          'resume_step': step, 'initial_dev500': initial_dev, 'initial_train128': initial_train,
                          'elapsed_seconds_including_startup': time.monotonic() - started}), flush=True)
        write_json(folder / 'export.json', outcome)
        commit()
        batches = _batches(rows, shared, config['policy'], epoch, epoch_cursor)
        measured = []
        audio_seconds = 0.
        gradient_checks = {}
        student.train()
        with shared.GPUUtilization() as utilization:
            for probe in range(PROBE_STEPS):
                if time.monotonic() + FINAL_RESERVE + evaluation_seconds * 2 >= deadline:
                    raise RuntimeError('GPU startup left insufficient budget for a real backward probe')
                batch = [rows[index] for index in batches[probe]['indices']]
                event = _update(student, teacher, optimizer, batch, shared, config['blank'],
                                config['peak_lr'], inspect=probe == 0)
                if probe == 0:
                    gradient_checks = event['gradient_checks']
                if probe >= 5:
                    measured.append(event['update_seconds'])
                    audio_seconds += sum(float(row['duration']) for row in batch)
                if (probe + 1) % 25 == 0:
                    print(json.dumps({'stage': 'discarded_backward_probe', 'variant': variant,
                                      'probe_step': probe + 1, **event, **utilization.summary()}), flush=True)
            average = sum(measured) / len(measured)
            seconds_per_step = average * 1.05 + evaluation_seconds / 1000 + .01
            available = deadline - time.monotonic() - FINAL_RESERVE
            capacity = min(len(batches), math.floor(available / seconds_per_step))
            if capacity < 500:
                raise RuntimeError('Measured throughput cannot fit a useful 500-update block')
            previous_plan = recovered['plan'] if recovered else None
            if previous_plan and step - previous_plan['start_step'] < previous_plan['max_updates']:
                # Keep the original cosine horizon exactly when an allocation
                # ended before its plan. A new claim never edits an old deadline.
                plan = previous_plan
                run_updates = min(capacity, plan['max_updates'] - (step - plan['start_step']))
            else:
                # Explicit resume after a completed segment creates a new,
                # recorded cosine segment while preserving optimizer moments.
                plan = {'start_step': step, 'max_updates': capacity, 'peak_lr': config['peak_lr'],
                        'warmup': config['warmup'], 'floor': config['lr_floor'],
                        'start_epoch': epoch, 'start_epoch_cursor': epoch_cursor,
                        'seed': SEED, 'policy': config['policy'], 'maximum_epochs': MAX_EPOCHS,
                        'batches_sha256': hashlib.sha256(json.dumps(batches[:capacity]).encode()).hexdigest(),
                        'previous_plan_sha256': _plan_sha(previous_plan) if previous_plan else None,
                        'allocation_id': allocation_id}
                run_updates = capacity
            allocation_plan = {'scheduler_plan': plan, 'updates_this_allocation': run_updates,
                               'average_update_seconds': average, 'guarded_seconds_per_step': seconds_per_step,
                               'audio_seconds_per_wall_second': audio_seconds / sum(measured),
                               'available_training_seconds': available, 'final_reserve_seconds': FINAL_RESERVE,
                               'deadline_unix': deadline_unix, 'startup_seconds': time.monotonic() - started,
                               'expected_additional_epochs': run_updates / (len(batches) / MAX_EPOCHS),
                               'probe_gradients': gradient_checks, 'probe_updates_discarded': PROBE_STEPS,
                               'resume': resume, **utilization.summary()}
            write_json(allocations / f'{allocation_id}_plan.json', allocation_plan)
            print(json.dumps({'fixed_training_plan': allocation_plan}), flush=True)
            commit()
            # Discard every probe update, optimizer change and random draw.
            if recovered:
                load_resume_state(student, optimizer, recovered, 'cuda')
            else:
                student.load_state_dict(torch.load(folder / 'initial_weights.pt', map_location='cpu', weights_only=True)['model'])
                optimizer = torch.optim.AdamW(student.parameters(), lr=config['peak_lr'], betas=(.9, .98),
                                              weight_decay=.01, fused=True)
                random.seed(SEED)
                np.random.seed(SEED)
                torch.manual_seed(SEED)
                torch.cuda.manual_seed_all(SEED)
            student.train()
            save_recovery(folder, student, optimizer, step, epoch, epoch_cursor, sha(config_path),
                          plan, allocation_id, commit)
            torch.cuda.reset_peak_memory_stats()
            last_checkpoint_step = step
            start_step = step
            last_evaluated_step = -1
            with (folder / f'events_{allocation_id}.jsonl').open('x') as events:
                for local_cursor in range(run_updates):
                    if time.monotonic() + FINAL_RESERVE + seconds_per_step * 2 >= deadline:
                        outcome['stop_reason'] = 'whole_allocation_deadline_reserve'
                        break
                    entry = batches[local_cursor]
                    batch = [rows[index] for index in entry['indices']]
                    scheduler_position = step - plan['start_step'] + 1
                    lr = learning_rate(scheduler_position, plan['max_updates'], peak=plan['peak_lr'],
                                       warmup=plan['warmup'], floor=plan['floor'] / plan['peak_lr'])
                    event = _update(student, teacher, optimizer, batch, shared, config['blank'], lr)
                    step += 1
                    epoch, epoch_cursor = entry['next_epoch'], entry['next_cursor']
                    event.update({'stage': 'training', 'variant': variant, 'step': step,
                                  'epoch': epoch, 'epoch_cursor': epoch_cursor,
                                  'allocation_id': allocation_id, 'scheduler_position': scheduler_position,
                                  'scheduler_max_updates': plan['max_updates'],
                                  'elapsed_seconds': time.monotonic() - started,
                                  'remaining_seconds': max(0., deadline - time.monotonic()),
                                  'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9})
                    if step % 25 == 0:
                        event.update(utilization.summary())
                        print(json.dumps(event, allow_nan=False), flush=True)
                    if step % 1000 == 0 or local_cursor + 1 == run_updates:
                        if time.monotonic() + FINAL_RESERVE + evaluation_seconds * 1.5 < deadline:
                            metrics = quick_metrics(student, dev, shared)
                            train_metrics = quick_metrics(student, train_probe, shared, train=True)
                            last_evaluated_step = step
                            event.update({'dev500': metrics, 'train128': train_metrics,
                                          'fit_diagnostic': 'overfitting' if train_metrics['wer'] < .2 <= metrics['wer']
                                          else 'underfitting' if train_metrics['wer'] >= .2 else 'both_below_20_percent'})
                            print(json.dumps({'evaluation': event}), flush=True)
                            if metrics['wer'] < best:
                                best = metrics['wer']
                                candidate = folder / f'deployment_{step:07d}_{allocation_id}.nemo'
                                _save_native(student, candidate)
                                shutil.copy2(candidate, folder / 'selected.nemo.next')
                                (folder / 'selected.nemo.next').replace(folder / 'selected.nemo')
                                outcome.update({'step': step, 'selected_sha256': sha(folder / 'selected.nemo'),
                                                'best_quick_wer': best, 'best_quick_cer': metrics['cer'],
                                                'selection': 'best context0 Dev500 WER; official CPU verification pending'})
                                write_json(folder / 'best.json', {'step': step, 'quick_dev': {'0': metrics},
                                           'weights_sha256': outcome['selected_sha256']})
                                write_json(folder / 'export.json', outcome)
                                commit()
                    events.write(json.dumps(event, allow_nan=False) + '\n')
                    events.flush()
                    if step % 500 == 0 or local_cursor + 1 == run_updates:
                        before = time.monotonic()
                        checkpoint = save_recovery(folder, student, optimizer, step, epoch, epoch_cursor,
                                                   sha(config_path), plan, allocation_id, commit)
                        last_checkpoint_step = step
                        print(json.dumps({'checkpoint': checkpoint.name, 'step': step,
                                          'checkpoint_seconds': time.monotonic() - before}), flush=True)
                    if step % 100 == 0 or local_cursor + 1 == run_updates:
                        write_json(folder / 'progress.json', {**event,
                                   'training_complete': step - plan['start_step'] == plan['max_updates'],
                                   'automatic_gpu_continuations': False})
                        commit()
            if step != last_checkpoint_step:
                save_recovery(folder, student, optimizer, step, epoch, epoch_cursor,
                              sha(config_path), plan, allocation_id, commit)
        outcome.update({'updates_completed': step, 'updates_this_allocation': step - start_step,
                        'scheduler_position': step - plan['start_step'], 'scheduler_max_updates': plan['max_updates'],
                        'training_complete': step - plan['start_step'] == plan['max_updates'],
                        'seconds': time.monotonic() - started, 'latest_epoch': epoch, 'latest_epoch_cursor': epoch_cursor,
                        'last_allocation_id': allocation_id,
                        'stop_reason': outcome.get('stop_reason', 'fixed_budget_plan_complete')})
        write_json(folder / 'export.json', outcome)
        write_json(allocations / f'{allocation_id}_result.json', outcome)
        print(json.dumps({'finished': outcome}), flush=True)
        commit()
        return outcome
    except Exception as error:
        write_json(allocations / f'{allocation_id}_error.json', {'error': repr(error), 'step': step,
                   'elapsed_seconds': time.monotonic() - started, 'automatic_retry': False})
        commit()
        raise
    finally:
        watchdog.cancel()


def evaluate_branch(commit=lambda: None, variant='5m'):
    if torch.cuda.is_available():
        raise RuntimeError('Native compressed finalization must be CPU only')
    spec = variant_spec(variant)
    root = spec['root']
    outcome = read_json(root / 'training/export.json')
    if sha(root / 'training/selected.nemo') != outcome['selected_sha256']:
        raise ValueError('Compressed selected checkpoint checksum differs')
    dependencies()
    from pretrained_ctc_cpu_optimize import optimize
    report = optimize(commit, root=root, context_override=0)
    report['compression'] = {'config_sha256': sha(root / 'training/config.json'),
                             'parameters': outcome['parameters'], 'teacher_sha256': outcome['teacher_sha256'],
                             'kept_teacher_layers': list(spec['kept']), 'variant': variant, 'student_context': [70, 0]}
    write_json(root / 'cpu_optimized/report.json', report)
    commit()
    return report

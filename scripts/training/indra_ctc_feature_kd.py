"""Audited acoustic-KD checks and an explicit resumable 1M capacity experiment.

The projection and teacher exist only during training. Deployment remains the
original 1,062,215-parameter character model. No autoregressive teacher logits,
BPE logit matching, new audio preparation, or automatic GPU continuation.
"""
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time

import torch
from torch import nn
from torch.nn import functional as F

try:
    from .indra_ctc import Config, IndraCTC
except ImportError:
    from indra_ctc import Config, IndraCTC


BASE = Path('/runs/experiments/compact_ctc_20261016_v1')
SMALL = BASE / 'indra_ctc_1m'
LARGE = BASE / 'pretrained_medium'
ROOT = BASE / 'indra_ctc_1m_fit_v2'
SEED = 20261018
PARAMETERS = 1062215
WARM_STEPS = 0
JOINT_STEPS = 60000
CHECK_INTERVAL = 1000
CHECKPOINT_INTERVAL = 250
HARD_SECONDS = 3600
FINAL_RESERVE = 75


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


def _dependencies():
    # Flat imports match the immutable source mounts in the standalone image.
    sys.path.insert(0, str(Path(__file__).parent))
    sys.path.insert(0, '/app/SAPC-template/utils')
    import indra_ctc_worker as small
    import pretrained_ctc_worker as shared
    import glm_asr_nano_dev_worker as official
    return small, shared, official


def student_forward(model, features, lengths, augment=False):
    """Expose the existing head input without adding parameters to the model."""
    captured = []
    hook = model.output_norm.register_forward_hook(lambda _module, _args, value: captured.append(value))
    try:
        logits, output_lengths = model(features, lengths, augment=augment)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise ValueError('Expected exactly one original student output_norm call')
    return logits, output_lengths, captured[0]


def teacher_encode(teacher, features, lengths):
    """Detached ordinary tensors: inference_mode targets cannot backpropagate MSE."""
    teacher.eval().requires_grad_(False)
    teacher.encoder.set_default_att_context_size([70, 0])
    with torch.no_grad():
        encoded, output_lengths = teacher.encoder(
            audio_signal=features.transpose(1, 2), length=lengths)
    if encoded.ndim != 3:
        raise ValueError('Teacher encoder must return [batch, channels, frames]')
    return encoded.transpose(1, 2).detach(), output_lengths


def aligned_features(student_h, student_lengths, teacher_h, teacher_lengths, input_lengths):
    """Both causal stems start at input frame zero: student[4*k] == teacher[k]."""
    if not torch.equal(student_lengths, (input_lengths + 1) // 2):
        raise ValueError('Student returned lengths disagree with the 20 ms time grid')
    if not torch.equal(teacher_lengths, (input_lengths + 7) // 8):
        raise ValueError(f'Teacher time grid mismatch: input={input_lengths.tolist()}, '
                         f'actual={teacher_lengths.tolist()}, expected={((input_lengths + 7) // 8).tolist()}')
    if student_h.shape[0] != teacher_h.shape[0] or len(input_lengths) != len(student_h):
        raise ValueError('Feature batch sizes differ')
    if (input_lengths <= 0).any() or (teacher_lengths > teacher_h.shape[1]).any():
        raise ValueError('Invalid valid-frame lengths')
    count = teacher_h.shape[1]
    positions = torch.arange(count, device=student_h.device) * 4
    valid = torch.arange(count, device=student_h.device)[None, :] < teacher_lengths[:, None]
    valid = valid & (positions[None, :] < student_lengths[:, None])
    if not torch.equal(valid.sum(1), teacher_lengths):
        raise ValueError('Teacher time grid extends beyond valid student frames')
    # The teacher can pad its output tensor beyond all valid outputs. Gather a
    # safe index for those masked positions; never truncate a valid frame.
    selected = student_h[:, positions.clamp(max=student_h.shape[1] - 1)]
    return selected, teacher_h.detach(), valid


def feature_loss(projection, student_h, student_lengths, teacher_h, teacher_lengths, input_lengths):
    student, teacher, valid = aligned_features(
        student_h, student_lengths, teacher_h, teacher_lengths, input_lengths)
    if student.shape[:2] != teacher.shape[:2] or not valid.any():
        raise ValueError('Projection/teacher shapes differ or no valid acoustic frames')
    # Select before projection/normalization as well as reduction. Invalid
    # padded values, including NaNs, must never reach differentiable operators.
    projected = projection(student[valid]).float()
    teacher = teacher[valid].float()
    if projected.shape != teacher.shape:
        raise ValueError('Projection width differs from teacher encoder width')
    student_norm = F.layer_norm(projected, (projected.shape[-1],))
    teacher_norm = F.layer_norm(teacher, (teacher.shape[-1],))
    # Index before reduction: padding contributes neither loss nor gradients.
    return (student_norm - teacher_norm).square().mean()


def deployment_checkpoint(model):
    count = sum(p.numel() for p in model.parameters())
    if count != PARAMETERS or model.config.classes != 39:
        raise ValueError('Deployment architecture changed')
    return {'model': model.state_dict(), 'config': asdict(model.config)}


def assert_causal_timegrid(teacher, student):
    """Run on actual selected checkpoints before allocating any GPU function."""
    teacher.eval().requires_grad_(False)
    student.eval()
    if any(module.training for module in teacher.modules()) or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError('Teacher must be frozen and entirely in evaluation mode')
    device = next(student.parameters()).device
    generator = torch.Generator(device=device).manual_seed(SEED)
    lengths = torch.tensor([1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65], device=device)
    features = torch.randn(len(lengths), 65, 80, generator=generator, device=device) - 10.
    # A realistic right-padded batch also tests valid lengths independently of
    # tensor width. A per-frame, causal model must ignore all later padding.
    for index, length in enumerate(lengths.tolist()):
        features[index, length:] = 0.
    with torch.no_grad():
        logits, small_lengths, hidden = student_forward(student, features, lengths)
        encoded, teacher_lengths = teacher_encode(teacher, features, lengths)
        aligned_features(hidden, small_lengths, encoded, teacher_lengths, lengths)
        reference, returned = teacher_encode(teacher, features[-1:], lengths[-1:])
        maximum = 0.
        cases = 0
        for boundary in (0, 8, 16, 24, 32, 56):
            changed = features[-1:].clone()
            changed[:, boundary + 1:] = torch.randn(
                changed[:, boundary + 1:].shape, generator=generator, device=device) * 3. - 7.
            actual, actual_lengths = teacher_encode(teacher, changed, lengths[-1:])
            if not torch.equal(returned, actual_lengths):
                raise ValueError('Teacher length changed after future perturbation')
            past = boundary // 8 + 1
            torch.testing.assert_close(actual[:, :past], reference[:, :past], atol=2e-5, rtol=2e-5,
                                       msg='Teacher has future acoustic dependence; GPU pilot refused')
            maximum = max(maximum, float((actual[:, :past] - reference[:, :past]).abs().max()))
            cases += 1
        # Truncation checks establish timestamps, rather than just agreeing
        # output counts. No later frame may be needed for output k at 8*k.
        for boundary in (0, 8, 16, 32, 64):
            prefix, prefix_lengths = teacher_encode(
                teacher, features[-1:, :boundary + 1], torch.tensor([boundary + 1], device=device))
            torch.testing.assert_close(prefix[:, :int(prefix_lengths[0])], reference[:, :int(prefix_lengths[0])],
                                       atol=2e-5, rtol=2e-5,
                                       msg='Teacher prefix time alignment differs; GPU pilot refused')
            cases += 1
    if student.training or any(module.training for module in teacher.modules()):
        raise ValueError('Preflight unexpectedly changed Torch modes')
    return {'short_odd_lengths': lengths.tolist(), 'causal_prefix_cases': cases,
            'future_max_absolute_error': maximum, 'teacher_width': encoded.shape[-1],
            'mapping': 'teacher frame k at input8*k; student frame4*k at input8*k',
            'student_output_shape': list(logits.shape), 'teacher_frozen_eval': True}


def _baseline_provenance():
    """Hash only remote-volume assets; neither weights nor audio are downloaded."""
    small, shared, _ = _dependencies()
    for name, root in (('small', SMALL), ('large', LARGE)):
        progress = read_json(root / 'training/progress.json')
        if progress.get('training_complete') is not True or progress['step'] != progress['max_updates']:
            raise RuntimeError(f'{name} baseline is incomplete; CPU preflight refuses GPU allocation')
    small_export = read_json(SMALL / 'training/export.json')
    large_export = read_json(LARGE / 'training/export.json')
    small_selected = SMALL / 'training/selected.pt'
    large_selected = LARGE / 'training/selected.nemo'
    if sha(small_selected) != small_export['selected_sha256'] or sha(large_selected) != large_export['selected_sha256']:
        raise ValueError('Selected baseline export checksum differs')
    if sha(small_selected) != read_json(SMALL / 'training/best.json')['weights_sha256']:
        raise ValueError('Selected small checkpoint is not the recorded best checkpoint')
    small_config = read_json(SMALL / 'training/config.json')
    large_config = read_json(LARGE / 'training/config.json')
    small_audit = read_json(SMALL / 'data/audit.json')
    large_audit = read_json(LARGE / 'data/audit.json')
    cache = read_json(LARGE / 'features_batched/complete.json')
    targets = read_json(LARGE / 'data/teacher/targets_report.json')
    checks = (
        (SMALL / 'data/audit.json', small_config['audit_sha256']),
        (SMALL / 'data/train.jsonl', small_audit['train_sha256']),
        (LARGE / 'data/audit.json', large_config['data_audit_sha256']),
        (LARGE / 'data/train.jsonl', small_audit['source_train_sha256']),
        (LARGE / 'data/train.jsonl', cache['identity']['train_sha256']),
        (LARGE / 'data/train.jsonl', targets['train_sha256']),
        (LARGE / 'features_batched/complete.json', small_config['feature_manifest_sha256']),
        (LARGE / 'base_ctc.nemo', cache['identity']['base_sha256']),
        (LARGE / 'base_ctc.nemo', large_config['base_sha256']),
        (LARGE / 'data/teacher/targets_report.json', small_audit['teacher_report_sha256']),
        (LARGE / 'data/teacher/targets_report.json', large_config['teacher_report_sha256']),
        (LARGE / 'data/teacher/targets.jsonl', targets['targets_sha256']),
        (LARGE / 'data/teacher/predictions.jsonl', targets['source_prediction_sha256']),
        (Path(__file__).with_name('indra_ctc.py'), small_config['model_sha256']),
        (Path(shared.__file__), small_config['shared_worker_sha256']),
        # The two baselines deliberately used different frozen shared-worker
        # revisions. Preserve both identities rather than rewriting either.
        (Path(__file__).with_name('baseline_main_pretrained_ctc_worker.py'), large_config['worker_sha256']),
    )
    for path, expected in checks:
        if sha(path) != expected:
            raise ValueError(f'Baseline/feature/Cohere provenance mismatch: {path}')
    if (small_audit['shared_source_records'] != cache['records'] or
            small_audit['records'] + small_audit['character_ctc_exclusions'] != cache['records'] or
            small_audit['train_dev_speaker_overlap'] != 0):
        raise ValueError('Small corpus coverage or speaker separation differs')
    if large_audit['train_dev_speaker_overlap'] != 0:
        raise ValueError('Teacher training and official Dev speakers overlap')
    policy = read_json(SMALL / 'gpu_benchmark.json')['selected']
    source_files = ('indra_ctc_feature_kd.py', 'modal_indra_ctc_feature_kd.py',
                    'indra_ctc.py', 'indra_ctc_worker.py', 'pretrained_ctc_worker.py',
                    'compact_ctc.py', 'compact_ctc_worker.py', 'baseline_main_pretrained_ctc_worker.py')
    return {'small_checkpoint_sha256': sha(small_selected), 'teacher_checkpoint_sha256': sha(large_selected),
            'small_config_sha256': sha(SMALL / 'training/config.json'),
            'teacher_config_sha256': sha(LARGE / 'training/config.json'),
            'small_export_sha256': sha(SMALL / 'training/export.json'),
            'teacher_export_sha256': sha(LARGE / 'training/export.json'),
            'audit_sha256': sha(SMALL / 'data/audit.json'),
            'train_sha256': sha(SMALL / 'data/train.jsonl'),
            'feature_manifest_sha256': sha(LARGE / 'features_batched/complete.json'),
            'cohere_report_sha256': sha(LARGE / 'data/teacher/targets_report.json'),
            'source_sha256': {name: sha(Path(__file__).with_name(name)) for name in source_files},
            'policy': policy, 'teacher_policy': read_json(LARGE / 'gpu_benchmark.json')['selected'],
            'teacher_policy_sha256': sha(LARGE / 'gpu_benchmark.json'), 'records': small_audit['records']}


def _load_models():
    from nemo.collections.asr.models import EncDecCTCModelBPE
    saved = torch.load(SMALL / 'training/selected.pt', map_location='cpu', weights_only=True)
    student = IndraCTC(Config(**saved['config'])).eval()
    student.load_state_dict(saved['model'], strict=True)
    deployment_checkpoint(student)
    teacher = EncDecCTCModelBPE.restore_from(str(LARGE / 'training/selected.nemo'),
                                           map_location=torch.device('cpu')).eval().requires_grad_(False)
    teacher.encoder.set_default_att_context_size([70, 0])
    teacher.preprocessor.featurizer.dither = 0.
    teacher.preprocessor.featurizer.pad_to = 0
    if str(teacher.cfg.preprocessor.normalize).lower() not in ('na', 'none', 'false'):
        raise ValueError('Teacher frontend uses sequence-wide normalization')
    return student, teacher


def acoustic_probe(model, preprocessor, rows, shared, device='cpu'):
    """No augmentation; identical normalized scoring for train and Dev probes."""
    import editdistance
    from compact_ctc import TextCodec
    from normalize_hyp import normalize_text
    codec = TextCodec()
    errors, denominators, empty, losses = [0, 0], [0, 0], 0, []
    previous = model.training
    model.eval()
    ordered = sorted(rows, key=lambda row: float(row['duration']))
    with torch.inference_mode():
        for offset in range(0, len(ordered), 8):
            batch = ordered[offset:offset + 8]
            audio = [shared.read_audio(row) for row in batch]
            lengths = torch.tensor([len(value) for value in audio], device=device)
            wave = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True).to(device)
            features, lengths = preprocessor(input_signal=wave, length=lengths)
            logits, lengths = model(features.transpose(1, 2), lengths, augment=False)
            for row, ids, length in zip(batch, logits.argmax(-1).cpu(), lengths.cpu().tolist()):
                text = normalize_text(codec.decode(ids[:length].tolist()))
                empty += not text.strip()
                references = ([row['norm_text_with_disfluency'], row['norm_text_without_disfluency']]
                              if 'norm_text_with_disfluency' in row else [normalize_text(row['text'])])
                for kind in (0, 1):
                    hypothesis = text.split() if kind == 0 else list(text)
                    candidates = []
                    for reference in references:
                        reference = reference.split() if kind == 0 else list(reference)
                        if reference:
                            candidates.append((min(editdistance.eval(reference, hypothesis), len(reference)), len(reference)))
                    error, count = min(candidates, key=lambda item: item[0] / item[1])
                    errors[kind] += error
                    denominators[kind] += count
            if all(row.get('tokens') for row in batch):
                value = shared.loss_ctc(logits, lengths, [row['tokens'] for row in batch], 0)
                losses.append((float(value), len(batch)))
    model.train(previous)
    return {'wer': errors[0] / denominators[0], 'cer': errors[1] / denominators[1],
            'empty': empty, 'records': len(rows), 'augmentation': False,
            'human_ctc_loss': sum(value * count for value, count in losses) / sum(count for _, count in losses) if losses else None,
            'scoring': 'normalized clipped edit distance; diagnostic, not final official SCTK'}


def probe(commit=lambda: None):
    """Cheap CPU diagnosis independent of ONNX export and GPU reservations."""
    if torch.cuda.is_available():
        raise RuntimeError('The diagnostic probe must run on CPU')
    started = time.monotonic()
    _, shared, official = _dependencies()
    torch.set_num_threads(4)
    student, teacher = _load_models()
    torch.set_num_threads(4)
    rows = shared.read_rows(SMALL / 'data/train.jsonl')
    train = sorted(rows, key=lambda row: hashlib.sha256(row['id'].encode()).digest())[:128]
    dev = official.manifest_rows(128)
    report = {'selected_sha256': sha(SMALL / 'training/selected.pt'),
              'train_ids_sha256': hashlib.sha256(json.dumps([row['id'] for row in train]).encode()).hexdigest(),
              'dev_ids_sha256': hashlib.sha256(json.dumps([row['id'] for row in dev]).encode()).hexdigest(),
              'train128': acoustic_probe(student, teacher.preprocessor, train, shared),
              'dev128': acoustic_probe(student, teacher.preprocessor, dev, shared),
              'device': 'cpu', 'purpose': 'Diagnose underfitting versus train/Dev gap; no model selection',
              'seconds': time.monotonic() - started}
    report['seconds'] = time.monotonic() - started
    write_json(SMALL / 'diagnostics/train_dev_probe128.json', report)
    commit()
    print(json.dumps({'cpu_train_dev_probe128': report}), flush=True)
    return report


def _batch_plan(rows, shared, policy):
    epoch_plans = [[batch[0] for batch in shared.update_plan(rows, SEED + epoch, **policy)]
                   for epoch in range(30)]
    plans = [batch for epoch in epoch_plans for batch in epoch]
    if len(plans) < WARM_STEPS + JOINT_STEPS:
        raise ValueError('Insufficient deterministic batches for the bounded pilot')
    audit = {'batches_sha256': hashlib.sha256(json.dumps(plans).encode()).hexdigest(),
             'planned_batches': len(plans),
             'epoch_batches': [len(epoch) for epoch in epoch_plans],
             'record_order_sha256': hashlib.sha256(json.dumps([row['id'] for row in rows]).encode()).hexdigest()}
    return plans, audit


def preflight(commit=lambda: None):
    if torch.cuda.is_available():
        raise RuntimeError('Feature-KD prerequisite must run in a CPU-only allocation')
    started = time.monotonic()
    provenance = _baseline_provenance()
    _, shared, _ = _dependencies()
    _, plan_audit = _batch_plan(shared.read_rows(SMALL / 'data/train.jsonl'), shared, provenance['policy'])
    torch.set_num_threads(2)
    student, teacher = _load_models()
    # NeMo may change the thread count during model restoration.
    torch.set_num_threads(2)
    # The feature-KD branch failed its actual NeMo time-grid prerequisite. This
    # separately named continuation deliberately retains transcript CTC only.
    lengths = torch.tensor([1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65])
    encoded, actual_lengths = teacher_encode(teacher, torch.zeros(len(lengths), 65, 80), lengths)
    grid_diagnostic = {'input_frames': lengths.tolist(), 'actual_output_frames': actual_lengths.tolist(),
                       'assumed_ceil8': ((lengths + 7) // 8).tolist(), 'feature_kd_enabled': False,
                       'reason': 'Previous acoustic feature alignment prerequisite failed; no guessed realignment'}
    # Before renting a GPU, prove a complete actual-data CTC backward pass on
    # the selected checkpoint. This catches invalid labels and dead gradients.
    rows = shared.read_rows(SMALL / 'data/train.jsonl')
    batch = sorted(rows, key=lambda row: (float(row['duration']), row['id']))[20:22]
    waves = [shared.read_audio(row) for row in batch]
    waveform = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True)
    with torch.no_grad():
        features, feature_lengths = teacher.preprocessor(input_signal=waveform,
            length=torch.tensor([len(wave) for wave in waves]))
    logits, output_lengths = student(features.transpose(1, 2), feature_lengths, augment=False)
    objective = _ctc_objective(shared, logits, output_lengths, batch)
    objective.backward()
    gradients = [parameter.grad for parameter in student.parameters() if parameter.grad is not None]
    if not torch.isfinite(objective) or not gradients or not all(torch.isfinite(value).all() for value in gradients):
        raise FloatingPointError('Actual-data CPU CTC prerequisite has nonfinite loss/gradients')
    if not any(value.count_nonzero() for value in gradients):
        raise FloatingPointError('Actual-data CPU CTC prerequisite has no nonzero gradients')
    report = {'actual_data_ctc': {'loss': float(objective.detach()), 'finite_nonzero_gradients': True,
                                  'records': len(batch)}, 'teacher_grid_diagnostic': grid_diagnostic,
              'teacher_width': encoded.shape[-1]}
    # Verify the branch is a byte-for-byte copy of the audited character data;
    # this also gives the unchanged CPU exporter the expected data root.
    folder = ROOT / 'training'
    folder.mkdir(parents=True, exist_ok=True)
    for filename in ('train.jsonl', 'audit.json'):
        (ROOT / 'data').mkdir(exist_ok=True)
        shutil.copy2(SMALL / 'data' / filename, ROOT / 'data' / filename)
    config = {**provenance, 'batch_plan': plan_audit, 'version': 2, 'seed': SEED, 'teacher_context': [70, 0],
              'teacher_width': report['teacher_width'], 'teacher_augmentation': False,
              'teacher_frame_ms': 80, 'student_frame_ms': 20, 'alignment': None,
              'experiment': '1M transcript-CTC capacity continuation; feature KD disabled',
              'kd_weight': 0., 'cohere_weight': .2, 'student_lr': 3e-4, 'projection_lr': None,
              'optimizer': 'fresh AdamW from selected baseline; betas=(.9,.98); weight_decay=.001',
              'projection_warm_steps': WARM_STEPS, 'joint_max_steps': JOINT_STEPS,
              'candidate_interval': CHECK_INTERVAL, 'checkpoint_interval': CHECKPOINT_INTERVAL,
              'gpu_hard_seconds': HARD_SECONDS, 'warm_start': 'selected best weights; fresh optimizer once',
              'scheduler': {'name': 'linear warmup then cosine', 'warmup': 100, 'floor_fraction': .1,
                            'planned_joint_steps': JOINT_STEPS}, 'training_dropout': 0., 'specaugment': False,
              'promotion_wer_absolute_improvement': 0., 'promotion_cer_nonregression': False,
              'deployment_parameters': PARAMETERS, 'automatic_gpu_continuations': False,
              'explicit_new_allocation_required': True, 'resumable': True}
    marker = folder / 'config.json'
    if marker.exists() and read_json(marker) != config:
        if (list(folder.glob('recovery_step_*.pt')) or
                list((folder / 'allocations').glob('*.json'))):
            raise ValueError('Training identity changed after allocation or recovery; resume refused')
        # Preparation alone never buys a GPU. Preserve its superseded identity
        # while permitting source review fixes before the first allocation.
        shutil.copy2(marker, folder / ('prepared_config_' + sha(marker) + '.json'))
    write_json(marker, config)
    report.update({'passed': True, 'config_sha256': sha(marker), 'seconds': time.monotonic() - started,
                   'small_checkpoint_sha256': provenance['small_checkpoint_sha256'],
                   'teacher_checkpoint_sha256': provenance['teacher_checkpoint_sha256']})
    write_json(ROOT / 'preflight.json', report)
    snapshot = ROOT / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for name in provenance['source_sha256']:
        shutil.copy2(Path(__file__).with_name(name), snapshot / name)
    commit()
    return report


def _ctc_objective(shared, logits, output_lengths, rows):
    loss = shared.loss_ctc(logits, output_lengths, [row['tokens'] for row in rows], 0)
    selected = [i for i, row in enumerate(rows) if row['teacher_tokens']]
    if selected:
        loss = loss + .2 * len(selected) / len(rows) * shared.loss_ctc(
            logits[selected], output_lengths[selected], [rows[i]['teacher_tokens'] for i in selected], 0)
    return loss


def _assert_gradients(loss, parameters, name):
    values = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    finite = all(torch.isfinite(value).all() for value in values if value is not None)
    nonzero = any(torch.count_nonzero(value).item() for value in values if value is not None)
    if not finite or not nonzero:
        raise FloatingPointError(f'{name} must give finite, nonzero gradients to the original student')
    return {'finite': True, 'nonzero': True}


def _bounded_teacher_encode(teacher, clean, lengths, rows, shared, policy):
    """Use the teacher's measured memory policy without changing student batches."""
    grouped = shared.update_plan(rows, SEED, **policy)
    features = [None] * len(rows)
    output_lengths = torch.empty_like(lengths)
    for wrapped in grouped:
        indices = wrapped[0]
        selected_lengths = lengths[indices]
        frames = int(selected_lengths.max())
        encoded, valid = teacher_encode(teacher, clean[indices, :frames], selected_lengths)
        for index, value, count in zip(indices, encoded, valid.tolist()):
            if features[index] is not None:
                raise ValueError('Teacher microbatch duplicated a recording')
            features[index] = value[:count]
            output_lengths[index] = count
    if any(value is None for value in features):
        raise ValueError('Teacher microbatch omitted a recording')
    return torch.nn.utils.rnn.pad_sequence(features, batch_first=True), output_lengths


def continuation_lr(step, config):
    import math
    schedule = config['scheduler']
    warmup = schedule['warmup']
    if step <= warmup:
        return config['student_lr'] * step / warmup
    fraction = min(1., (step - warmup) / (schedule['planned_joint_steps'] - warmup))
    cosine = (1. + math.cos(math.pi * fraction)) / 2.
    return config['student_lr'] * (schedule['floor_fraction'] + (1. - schedule['floor_fraction']) * cosine)


def plan_position(cursor, epoch_batches):
    for epoch, count in enumerate(epoch_batches):
        if cursor < count:
            return epoch, cursor
        cursor -= count
    if cursor == 0:
        return len(epoch_batches), 0
    raise ValueError('Recovery cursor exceeds the immutable full-corpus batch plan')


def capture_rng(np):
    return {'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
            'python_rng': random.getstate(), 'numpy_rng': np.random.get_state()}


def restore_rng(saved, np):
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    torch.set_rng_state(saved['torch_rng'])
    torch.cuda.set_rng_state_all(saved['cuda_rng'])


def save_recovery(folder, student, optimizer, cursor, best, config_sha, config, np, commit):
    """Every generation is immutable; the small pointer is published last."""
    path = folder / f'recovery_step_{cursor:07d}.pt'
    epoch, batch_cursor = plan_position(cursor, config['batch_plan']['epoch_batches'])
    if path.exists():
        pointer = read_json(folder / 'recovery_latest.json')
        if pointer['step'] != cursor or pointer['sha256'] != sha(path):
            raise ValueError('Immutable recovery generation exists with a different pointer')
        return pointer
    state = {'student': deployment_checkpoint(student), 'optimizer': optimizer.state_dict(),
             'projection': None, 'cursor': cursor, 'step': cursor, 'epoch': epoch,
             'batch_cursor': batch_cursor, 'best': best, 'config_sha256': config_sha,
             'batch_plan_sha256': config['batch_plan']['batches_sha256'],
             'scheduler': {'identity': config['scheduler'], 'last_step': cursor,
                           'next_lr': continuation_lr(cursor + 1, config)},
             'resumable': True, **capture_rng(np)}
    pending = path.with_suffix('.pt.next')
    torch.save(state, pending)
    pending.replace(path)
    pointer = {'path': path.name, 'sha256': sha(path), 'step': cursor,
               'epoch': epoch, 'batch_cursor': batch_cursor, 'resumable': True}
    write_json(folder / 'recovery_latest.json', pointer)
    commit()
    print(json.dumps({'checkpoint_saved': pointer}), flush=True)
    return pointer


def load_recovery(folder, student, optimizer, config_sha, config, np):
    pointer_path = folder / 'recovery_latest.json'
    generations = sorted(folder.glob('recovery_step_*.pt'))
    if not pointer_path.exists() and not generations:
        return 0, None, None
    pointer = read_json(pointer_path) if pointer_path.exists() else None
    # A process can die after the complete atomic generation rename but before
    # publishing its pointer. Recover that complete generation without deleting
    # or overwriting any older artifact.
    if generations and (pointer is None or generations[-1].name > pointer['path']):
        latest = generations[-1]
        pointer = {'path': latest.name, 'sha256': sha(latest),
                   'step': int(latest.stem.rsplit('_', 1)[1])}
    path = folder / pointer['path']
    if path.name != pointer['path'] or sha(path) != pointer['sha256']:
        raise ValueError('Recovery pointer path or checksum differs')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if (saved['config_sha256'] != config_sha or
            saved['batch_plan_sha256'] != config['batch_plan']['batches_sha256'] or
            saved['scheduler']['identity'] != config['scheduler'] or
            saved['scheduler']['last_step'] != saved['step'] or
            saved.get('resumable') is not True or saved['projection'] is not None):
        raise ValueError('Recovery recipe, scheduler or objective identity changed')
    if ((saved['epoch'], saved['batch_cursor']) != plan_position(saved['cursor'], config['batch_plan']['epoch_batches'])
            or saved['step'] != saved['cursor'] or saved['step'] != pointer['step']):
        raise ValueError('Recovery epoch/batch cursor is inconsistent')
    write_json(pointer_path, {'path': path.name, 'sha256': pointer['sha256'], 'step': saved['step'],
                             'epoch': saved['epoch'], 'batch_cursor': saved['batch_cursor'], 'resumable': True})
    student.load_state_dict(saved['student']['model'], strict=True)
    if saved['student']['config'] != asdict(student.config):
        raise ValueError('Recovery deployment architecture changed')
    optimizer.load_state_dict(saved['optimizer'])
    # Restore after any startup/evaluation, immediately before the next update.
    return saved['cursor'], saved['best'], saved


def _select_candidate(folder, student, metrics, step, outcome, config_sha):
    path = folder / f'candidate_{step:07d}.pt'
    if path.exists():
        raise ValueError('Immutable candidate checkpoint already exists')
    torch.save(deployment_checkpoint(student), path.with_suffix('.pt.next'))
    path.with_suffix('.pt.next').replace(path)
    write_json(path.with_suffix('.json'), {'step': step, 'quick_dev': metrics, 'sha256': sha(path),
                                         'config_sha256': config_sha})
    if metrics['wer'] < outcome['best_quick_wer']:
        pending = folder / 'selected.pt.next'
        shutil.copy2(path, pending)
        pending.replace(folder / 'selected.pt')
        outcome.update({'promoted': True, 'selected_sha256': sha(folder / 'selected.pt'),
                        'step': step, 'best_quick_wer': metrics['wer'], 'selected_metrics': metrics,
                        'selection': 'Lowest held-out Dev500 WER; baseline also eligible'})
        write_json(folder / 'best.json', {'step': step, 'quick_dev': metrics,
                                         'weights_sha256': outcome['selected_sha256']})
        write_json(folder / 'export.json', outcome)


def fit(commit=lambda: None, started=None, allocation=None, deadline_unix=None):
    """Exact-state continuation under one explicitly claimed allocation deadline."""
    import numpy as np
    started = time.monotonic() if started is None else started
    if not allocation or deadline_unix is None:
        raise ValueError('An explicit, uniquely claimed allocation and original deadline are required')
    deadline = min(started + HARD_SECONDS, time.monotonic() + max(0., deadline_unix - time.time()))
    if deadline - time.monotonic() <= FINAL_RESERVE:
        raise RuntimeError('Allocation expired before GPU work; a retry cannot reset its deadline')
    if not torch.cuda.is_available():
        raise RuntimeError('Fitting requires the explicitly budgeted L40S allocation')
    folder = ROOT / 'training'
    config_path = folder / 'config.json'
    config, prerequisite = read_json(config_path), read_json(ROOT / 'preflight.json')
    config_sha = sha(config_path)
    if prerequisite.get('passed') is not True or prerequisite['config_sha256'] != config_sha:
        raise ValueError('CPU CTC prerequisite is missing or stale')
    provenance = _baseline_provenance()
    if any(config.get(key) != value for key, value in provenance.items()):
        raise ValueError('Prepared baseline/data/source identity changed')
    if config['kd_weight'] != 0. or config['specaugment'] or config['training_dropout'] != 0.:
        raise ValueError('This capacity branch requires its explicit transcript-only no-augmentation recipe')
    allocations = folder / 'allocations'
    allocations.mkdir(exist_ok=True)
    claim_path = allocations / (allocation + '.json')
    with claim_path.open('x') as stream:
        json.dump({'allocation': allocation, 'started_unix': time.time(), 'deadline_unix': deadline_unix,
                   'config_sha256': config_sha, 'hard_seconds': HARD_SECONDS, 'automatic_retry': False}, stream)
    commit()
    watchdog = threading.Timer(max(.01, deadline - time.monotonic() - 3), lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    cursor = 0
    outcome = None
    stop_reason = 'planned_update_limit'
    timings, gradient_report = [], {}
    try:
        small, shared, official = _dependencies()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        student, teacher = _load_models()
        student, frontend = student.cuda(), teacher.preprocessor.cuda()
        # The frozen encoder is unused in this explicitly CTC-only branch.
        del teacher
        torch.set_num_threads(2)
        for module in student.modules():
            if isinstance(module, nn.Dropout):
                module.p = config['training_dropout']
        optimizer = torch.optim.AdamW(student.parameters(), lr=config['student_lr'],
                                     betas=(.9, .98), weight_decay=.001, fused=True)
        if not (folder / 'export.json').exists():
            shutil.copy2(SMALL / 'training/selected.pt', folder / 'baseline_reference.pt')
            shutil.copy2(folder / 'baseline_reference.pt', folder / 'selected.pt')
            metrics = read_json(SMALL / 'training/best.json')['quick_dev']
            outcome = {'promoted': False, 'selected_sha256': sha(folder / 'selected.pt'),
                       'baseline_sha256': config['small_checkpoint_sha256'], 'config_sha256': config_sha,
                       'step': 0, 'best_quick_wer': metrics['wer'], 'baseline_metrics': metrics,
                       'selection': 'Lowest held-out Dev500 WER; baseline also eligible',
                       'model': {'parameters': PARAMETERS, 'classes': 39}, 'projection_excluded': True}
            write_json(folder / 'export.json', outcome)
            commit()
        else:
            outcome = read_json(folder / 'export.json')
        cursor, recovered_best, recovered = load_recovery(folder, student, optimizer, config_sha, config, np)
        if recovered_best is not None and abs(recovered_best - outcome['best_quick_wer']) > 1e-12:
            raise ValueError('Recovery and selection best WER differ')
        rows = shared.read_rows(ROOT / 'data/train.jsonl')
        plans, plan_audit = _batch_plan(rows, shared, config['policy'])
        if plan_audit != config['batch_plan']:
            raise ValueError('Deterministic full-corpus batches differ from CPU preflight')
        dev = official.manifest_rows(500)
        train_probe = sorted(rows, key=lambda row: hashlib.sha256(row['id'].encode()).digest())[:128]
        dev_probe = official.manifest_rows(128)
        print(json.dumps({'stage': 'cache_loading', 'allocation': allocation, 'resumed_step': cursor,
                          'feature_kd_enabled': False, 'specaugment': False, 'training_dropout': 0.,
                          'remaining_seconds': deadline - time.monotonic()}), flush=True)
        shared.load_feature_cache()
        if recovered is not None:
            restore_rng(recovered, np)
            del recovered
        student.train().requires_grad_(True)
        save_recovery(folder, student, optimizer, cursor, outcome['best_quick_wer'], config_sha, config, np, commit)
        dev_seconds = 12.
        torch.cuda.reset_peak_memory_stats()
        event = {'step': cursor, 'allocation': allocation}
        with shared.GPUUtilization() as utilization, (folder / 'events.jsonl').open('a') as events, ThreadPoolExecutor(1) as pool:
            future = (pool.submit(shared.load_wave_batch, [rows[index] for index in plans[cursor]])
                      if cursor < JOINT_STEPS else None)
            while cursor < JOINT_STEPS:
                estimate = max(timings[-20:], default=.15)
                if time.monotonic() + FINAL_RESERVE + dev_seconds * 1.5 + estimate * 2 >= deadline:
                    stop_reason = 'allocation_time_reserve'
                    break
                batch = [rows[index] for index in plans[cursor]]
                before = time.monotonic()
                values, lengths = future.result()
                data_wait = time.monotonic() - before
                future = (pool.submit(shared.load_wave_batch, [rows[index] for index in plans[cursor + 1]])
                          if cursor + 1 < JOINT_STEPS else None)
                clean = values.transpose(1, 2).cuda(non_blocking=True).float()
                lengths = lengths.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                lr = continuation_lr(cursor + 1, config)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, output_lengths = student(clean, lengths, augment=False)
                loss = _ctc_objective(shared, logits, output_lengths, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite transcript CTC continuation loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
                if cursor == 0:
                    gradient_report = {'ctc': {'finite': True, 'nonzero': any(
                        p.grad is not None and p.grad.count_nonzero() for p in student.parameters())}}
                    if not gradient_report['ctc']['nonzero']:
                        raise FloatingPointError('Actual GPU CTC gradients are all zero')
                optimizer.step()
                torch.cuda.synchronize()
                cursor += 1
                elapsed = time.monotonic() - before
                timings.append(elapsed)
                epoch, batch_cursor = plan_position(cursor, plan_audit['epoch_batches'])
                event = {'step': cursor, 'epoch': epoch, 'cursor': batch_cursor,
                         'global_batch_cursor': cursor, 'allocation': allocation,
                         'loss': float(loss.detach()), 'lr': lr, 'grad_norm': float(norm),
                         'records': len(batch), 'audio_seconds': sum(float(row['duration']) for row in batch),
                         'update_seconds': elapsed, 'data_wait_seconds': data_wait,
                         'elapsed_seconds': time.monotonic() - started,
                         'remaining_seconds': max(0., deadline - time.monotonic()),
                         'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9}
                if cursor % 25 == 0 or cursor <= 3:
                    event.update(utilization.summary())
                    event['audio_seconds_per_second'] = event['audio_seconds'] / elapsed
                    print(json.dumps(event), flush=True)
                if cursor % CHECK_INTERVAL == 0 or cursor == JOINT_STEPS:
                    before_eval = time.monotonic()
                    metrics = small.quick_dev(student, dev, frontend)
                    event['dev500'] = metrics
                    event['train128'] = acoustic_probe(student, frontend, train_probe, shared, 'cuda')
                    event['dev128'] = acoustic_probe(student, frontend, dev_probe, shared, 'cuda')
                    event['overfit_gap_wer'] = event['dev128']['wer'] - event['train128']['wer']
                    event['train_probe_below_20_percent_wer_and_cer'] = (
                        event['train128']['wer'] < .2 and event['train128']['cer'] < .2)
                    dev_seconds = time.monotonic() - before_eval
                    _select_candidate(folder, student, metrics, cursor, outcome, config_sha)
                    print(json.dumps({'validation': event, 'evaluation_seconds': dev_seconds}), flush=True)
                events.write(json.dumps(event, allow_nan=False) + '\n')
                events.flush()
                if cursor % CHECKPOINT_INTERVAL == 0 or event.get('dev500'):
                    save_recovery(folder, student, optimizer, cursor, outcome['best_quick_wer'],
                                  config_sha, config, np, commit)
                if cursor % 25 == 0 or event.get('dev500'):
                    write_json(folder / 'progress.json', {**event, 'max_updates': JOINT_STEPS,
                        'training_complete': cursor == JOINT_STEPS, 'resumable': True,
                        'gradient_checks': gradient_report, 'automatic_gpu_continuations': False})
            # Always save the final successful update before the soft reserve.
            save_recovery(folder, student, optimizer, cursor, outcome['best_quick_wer'],
                          config_sha, config, np, commit)
            write_json(folder / 'progress.json', {**event, 'max_updates': JOINT_STEPS,
                'training_complete': cursor == JOINT_STEPS, 'resumable': True,
                'stop_reason': stop_reason, 'automatic_gpu_continuations': False})
        outcome.update({'seconds': time.monotonic() - started, 'joint_steps_completed': cursor,
                        'training_complete': cursor == JOINT_STEPS, 'stop_reason': stop_reason,
                        'last_allocation': allocation, 'resumable': True})
        write_json(folder / 'export.json', outcome)
        write_json(allocations / (allocation + '_result.json'), outcome)
        commit()
        return outcome
    except Exception as error:
        write_json(folder / 'error.json', {'error': repr(error), 'step': cursor,
                   'allocation': allocation, 'elapsed_seconds': time.monotonic() - started,
                   'automatic_retry': False, 'resumable_from_last_committed_recovery': True})
        commit()
        raise
    finally:
        watchdog.cancel()


def evaluate_branch(commit=lambda: None):
    """Explicit CPU action only after promotion; unchanged exporter, branch roots."""
    if torch.cuda.is_available():
        raise RuntimeError('Feature-KD final evaluation must run entirely on CPU')
    outcome = read_json(ROOT / 'training/export.json')
    if not outcome.get('promoted'):
        return {'skipped': True, 'reason': 'Pilot did not meet Dev500 promotion threshold; baseline retained'}
    if sha(ROOT / 'training/selected.pt') != outcome['selected_sha256']:
        raise ValueError('Promoted branch selected checksum differs')
    small, _, _ = _dependencies()
    import indra_ctc_cpu_worker as evaluation
    old_small, old_evaluation = small.ROOT, evaluation.ROOT
    try:
        small.ROOT = evaluation.ROOT = ROOT
        report = evaluation.evaluate(commit)
    finally:
        small.ROOT, evaluation.ROOT = old_small, old_evaluation
    report['feature_kd_branch'] = {'config_sha256': sha(ROOT / 'training/config.json'),
        'baseline_sha256': outcome['baseline_sha256'], 'projection_excluded': True,
        'promotion_dev500': outcome['selected_metrics'],
        'final_accuracy_scope': 'disjoint Dev1000; not used in student updates or checkpoint selection'}
    write_json(ROOT / 'evaluation/report.json', report)
    commit()
    return report

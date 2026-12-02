"""Full-weight Moonshine training with the blocked SOAP optimizer: SFT, distillation, RL.

    python -m moonshine.train --config configs/sft_continue_6gb.json --run runs/sft_continue_v1
    python -m moonshine.train --config configs/sft_continue_6gb.json --run runs/probe --probe-memory

Objectives, chosen by the config:
  SFT (default)   cross-entropy on the reference transcript (teacher forcing).
  Distillation    add "teacher": <checkpoint> and "kd_weight": a in (0, 1]; the loss becomes
                  (1 - a) * CE + a * KL(teacher || student), optional "kd_temperature".
                  The teacher must use the same tokenizer (Tiny, Base, and students down to m10).
  RL              "objective": "rl" plus an "rl" settings block (see rl.py). The frozen
                  reference policy is config["init"]. A teacher, if given, joins the anchor.
`init` may be a plain Hugging Face checkpoint, a cut-down student (student.py) or an upcycled
mixture of experts (moe.py). For an MoE, "moe": {"aux_weight": 0.01, "router_lr_multiplier": 10}
adds the load-balancing loss and trains the routers at a higher learning rate (SFT/KD only).
Data: "balanced" draws equally from duration buckets; "etiology_oversampling": {etiology: factor}
adds extra presentations of the hardest etiologies, played at a random speed from
"oversample_speed_range" (see data.oversample_by_etiology).
"stem_strides": [64, 3, 1] halves the stem's downsampling (12 ms frames instead of 24 ms; stem.py).
"stable_losses": true switches CE, KL and RL log-probs to the log-space forms of Barron et
al. (2026) that keep the target gradient past the FP32 precision cliff (see losses.py); it is
part of the recipe and defaults to false so earlier runs resume unchanged.

Fresh run: weights come from config["init"]; with init_optimizer=true the SOAP state
saved next to them (trainer.pt) is loaded too, so training continues smoothly.

Resume: run the same command again. Training continues from <run>/latest.json with the
optimizer state, data position and random state, and gives exactly the same result as an
uninterrupted run. For unattended runs use `python -m moonshine.supervise`, which restarts
training after a crash.

What keeps a run resumable:
  - A checkpoint is written every `checkpoint_every` updates and every
    `checkpoint_every_minutes` minutes, so a crash loses at most a few minutes.
  - Ctrl-C / SIGTERM finish the current update, save a checkpoint, then exit.
  - Every file is written to a temporary name and renamed, and latest.json is only
    updated after the checkpoint is complete, so a crash mid-save leaves the previous
    checkpoint intact.
  - Only the training recipe is locked on resume (see OPERATIONAL_KEYS). Logging, eval
    and checkpoint cadence, and thread counts may be changed between restarts.
  - The Train manifest's hash is recorded; resuming on different data is refused.

Run folder layout:
  config.json         the recipe (a resumed run must use the identical config)
  events.jsonl        one JSON line per logged update and per Dev evaluation
  latest.json         pointer to the newest resumable checkpoint
  checkpoints/step_*  resumable checkpoints (HF model + trainer.pt), newest few kept
  best/               model with the best Dev WER so far (plain HF format)
  evaluations/<tag>/  Dev transcripts and scores
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time

import numpy as np

# Variable-length work (RL sampling especially) fragments the CUDA cache: a local RL run hit
# out-of-memory with 1.5 GB reserved but unused. Expandable segments avoid that. Must be set
# before the first CUDA allocation; an explicit environment setting still wins.
for _name in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF'):  # new and older torch spelling
    os.environ.setdefault(_name, 'expandable_segments:True')
import torch  # noqa: E402  (after the allocator setting above)

from .data import (add_target_tokens, balance_by_duration, keep_training_fields, oversample_by_etiology,
                   plan_epoch, read_jsonl, resolve, sha256, to_model_device, write_json)
from . import families, losses
from .soap import BlockSOAP


# Config keys that don't change what is learned, so they may differ when a run resumes.
# Every other key is part of the recipe and must match the run's saved config.json.
OPERATIONAL_KEYS = {
    'log_every', 'eval_every', 'eval_at_start', 'eval_window_seconds', 'eval_beams', 'eval_limit', 'eval_max_items', 'eval_max_padded_seconds',
    'checkpoint_every', 'checkpoint_every_minutes', 'keep_checkpoints',
    'audio_readers', 'feature_workers', 'prefetch_updates', 'torch_threads',
    # Memory/speed trade-offs with identical math:
    'gradient_checkpointing', 'loss_tokens_per_forward',
}


def release_freed_memory():
    """Ask glibc to hand freed heap memory back to the OS (setup leaves a lot behind)."""
    import ctypes
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError:
        pass


def recipe(config):
    return {key: value for key, value in config.items() if key not in OPERATIONAL_KEYS}


# ---------------------------------------------------------------------------
# Batching helpers
# ---------------------------------------------------------------------------

BATCH_TIMEOUT_SECONDS = 600


def wait_for_batch(future):
    """Wait for a prefetched batch, but not forever.

    On Modal, a read from the network volume occasionally never returns. Without a limit
    the trainer would wait forever with an idle (billed) GPU. Instead the process exits
    at once, and the supervisor / Modal retry resumes from the last checkpoint.
    os._exit is needed: a normal exception would still hang at shutdown, joining the
    stuck reader thread. Checkpoints are written atomically, so exiting here is safe.
    """
    from concurrent.futures import TimeoutError as FutureTimeout
    try:
        return future.result(timeout=BATCH_TIMEOUT_SECONDS)
    except FutureTimeout:
        print(f'A training batch took over {BATCH_TIMEOUT_SECONDS} s to load (stalled audio read); '
              'exiting so the run restarts from its last checkpoint.', flush=True)
        os._exit(3)


def split_by_token_budget(batch, max_padded_tokens):
    """Yield row slices of a batch so that rows x target width stays within the budget."""
    width = batch['labels'].shape[1]
    if width > max_padded_tokens:
        raise RuntimeError('A single transcript is longer than loss_tokens_per_forward')
    rows_per_slice = max(1, max_padded_tokens // width)
    for start in range(0, len(batch['labels']), rows_per_slice):
        yield {key: value[start:start + rows_per_slice] for key, value in batch.items()}


def format_duration(seconds):
    """e.g. 23412 -> '6h 30m'."""
    minutes = int(seconds // 60)
    return f'{minutes // 60}h {minutes % 60:02d}m'


def code_fingerprint():
    """SHA-256 over the moonshine package sources: logged at start so a run proves which code it ran."""
    import hashlib
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


class GpuUtilization:
    """Samples GPU utilization (%) every 0.5 s in a background thread, via NVML.

    `window()` returns the mean and the fraction of samples above 80% since the last call,
    so each logged update shows how busy the GPU really was. Disabled without a GPU/NVML.
    """

    def __init__(self):
        import threading
        self.samples = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.thread = None
            return

        def sample():
            while not self.stop.wait(0.5):
                value = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                with self.lock:
                    self.samples.append(value)

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()

    def window(self):
        with self.lock:
            samples, self.samples = self.samples, []
        if not samples:
            return {}
        return {'gpu_util_mean': round(sum(samples) / len(samples), 1),
                'gpu_util_above_80': round(sum(v > 80 for v in samples) / len(samples), 2)}

    def close(self):
        self.stop.set()


class EtaClock:
    """Estimate the remaining training time from recent wall-clock time per update.

    The time between consecutive updates includes Dev evaluations and checkpoint saves,
    so the estimate reflects real progress, not just GPU compute.
    """

    def __init__(self, window=100):
        self.intervals = deque(maxlen=window)
        self.last_tick = None

    def tick(self):
        """Call once after every optimizer update."""
        now = time.monotonic()
        if self.last_tick is not None:
            self.intervals.append(now - self.last_tick)
        self.last_tick = now

    def seconds_per_update(self):
        return sum(self.intervals) / len(self.intervals) if self.intervals else None

    def report(self, updates_left_in_epoch, updates_left_in_run):
        per_update = self.seconds_per_update()
        if per_update is None:
            return {}
        run_seconds = per_update * updates_left_in_run
        finish = datetime.now(timezone.utc) + timedelta(seconds=run_seconds)
        return {'seconds_per_update': round(per_update, 2),
                'eta_epoch': format_duration(per_update * updates_left_in_epoch),
                'eta_run': format_duration(run_seconds),
                'eta_finish_utc': finish.strftime('%Y-%m-%d %H:%M')}


def learning_rate(update, total_updates, config):
    """Linear warmup to peak_lr, then cosine decay to final_lr_fraction * peak_lr."""
    peak = config['peak_lr']
    warmup = max(1, config['warmup_updates'])
    warm = min(1.0, (update + 1) / warmup)
    progress = min(1.0, max(0.0, (update - warmup) / max(1, total_updates - warmup)))
    floor = config['final_lr_fraction']
    cosine = floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return peak * warm * cosine


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(self, config, run_dir, max_hours=None):
        self.config = config
        self.run_dir = run_dir
        self.max_hours = max_hours
        self.family = families.by_name(config.get('family', 'moonshine'))
        if config.get('task_prompt'):  # Granite: the instruction the transcript follows
            self.family.task_prompt = config['task_prompt']
        run_dir.mkdir(parents=True, exist_ok=True)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ----- logging -------------------------------------------------------

    def log(self, event):
        event = {**event, 'utc': datetime.now(timezone.utc).isoformat()}
        with (self.run_dir / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
        print(json.dumps(event, allow_nan=False), flush=True)

    # ----- model ---------------------------------------------------------

    def autocast(self):
        if self.device == 'cuda':
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return torch.autocast('cpu', enabled=False)

    def load_model(self, checkpoint_dir):
        """Load a plain HF checkpoint or a cut-down student (design.json) for training."""
        from .designs import Design
        design_file = Path(checkpoint_dir) / 'design.json'
        self.student_design = Design(**json.loads(design_file.read_text())) if design_file.exists() else None
        moe_file = Path(checkpoint_dir) / 'moe.json'
        self.moe_spec = json.loads(moe_file.read_text()) if moe_file.exists() else None
        model = self.family.load(checkpoint_dir).to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        if self.config['gradient_checkpointing']:
            # Granite's top-level wrapper refuses checkpointing; its LLM (the bulk of the compute) accepts it.
            target = model if model.supports_gradient_checkpointing else getattr(model, 'language_model', model)
            target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            if self.family.name == 'granite':  # the conformer encoder has no checkpointing switch of its own
                families.checkpoint_layers(model.encoder.layers)
        model.config.use_cache = False
        model.generation_config.max_length = None  # generate() uses max_new_tokens instead
        self.family.prepare_for_training(model)  # dropout off; BatchNorm statistics frozen
        model.train()
        return model

    def set_encoder_frozen(self, frozen):
        """Freeze or unfreeze the audio encoder (stem + encoder layers).

        Used after a vocabulary switch: the encoder is already trained, so for the first
        `freeze_encoder_updates` updates only the decoder adapts to the new vocabulary.
        Frozen parameters get no gradient, so SOAP leaves them (and their state) untouched.
        """
        if getattr(self, 'encoder_frozen', False) == frozen:
            return
        for parameter in self.family.encoder_module(self.model).parameters():
            parameter.requires_grad_(not frozen)
        self.encoder_frozen = frozen
        self.log({'event': 'encoder_frozen' if frozen else 'encoder_unfrozen', 'step': self.step})

    def loss(self, batch, encoder_outputs=None):
        """Teacher-forced loss on the reference transcript.

        Plain SFT: cross-entropy. With a teacher (config 'teacher' and kd_weight > 0):
            (1 - kd_weight) * CE + kd_weight * KL(teacher || student) at kd_temperature,
        where both models see the same reference decoder inputs.
        encoder_outputs: the student's encoder output for this batch, if already computed
        (RL computes it once per update); the teacher always runs its own encoder.
        """
        labels = batch['labels']
        inputs = self.family.model_inputs(batch)
        with self.autocast():
            if encoder_outputs is None:
                logits = self.model(**inputs, use_cache=False).logits
            else:
                decoder_inputs = {key: value for key, value in inputs.items() if key not in self.family.encoder_keys}
                logits = self.model(encoder_outputs=encoder_outputs, attention_mask=inputs['attention_mask'],
                                    **decoder_inputs, use_cache=False).logits
            stable = self.config.get('stable_losses', False)
            ce = losses.cross_entropy(logits, labels, stable=stable)
            kd_weight = self.config.get('kd_weight', 0.0)
            if self.teacher is None or not kd_weight:
                loss = ce
            else:
                with torch.no_grad():
                    teacher_logits = self.teacher(**inputs, use_cache=False).logits
                kd = losses.distillation(logits, teacher_logits, labels, self.config.get('kd_temperature', 1.0),
                                         stable=stable)
                loss = (1 - kd_weight) * ce + kd_weight * kd
            if self.moe_modules:  # Switch-style load balancing, summed over the MoE layers
                aux_weight = self.config.get('moe', {}).get('aux_weight', 0.01)
                loss = loss + aux_weight * sum(module.aux for module in self.moe_modules)
            return loss

    def train_on_update(self, cpu_batches, row_groups):
        """Forward/backward over all microbatches of one update, then one optimizer step.

        Returns (mean loss, gradient norm, target tokens, extra stats).
        SFT/KD: each piece is weighted by its share of target tokens, so the gradient equals
        that of the mean loss over every token in the update.
        RL: each microbatch is weighted by its share of recordings (see rl.py).
        """
        total_tokens = sum(int((batch['labels'] != -100).sum()) for batch in cpu_batches)
        total_rows = sum(len(rows) for rows in row_groups)
        self.optimizer.zero_grad(set_to_none=True)
        mean_loss = torch.zeros((), device=self.device)  # kept on the GPU: no sync per microbatch
        rl_stats = []

        def to_device(cpu_batch):
            return to_model_device(cpu_batch, self.device)

        def backward(loss, share):
            """Accumulate share * gradient; backward right away so activations are freed."""
            (loss * share).backward()
            return loss.detach() * share

        # One autocast region for the whole update: the BF16 copies of the FP32 weights are cast
        # once and reused by every microbatch instead of being recomputed for each one.
        with self.autocast():
            for cpu_batch, rows in zip(cpu_batches, row_groups):
                if self.rl is not None:
                    share = len(rows) / total_rows
                    loss, stats = self.rl.loss(to_device(cpu_batch), rows, self.loss)
                    mean_loss += backward(loss, share)
                    rl_stats.append((stats, share))
                else:
                    for piece in split_by_token_budget(cpu_batch, self.config['loss_tokens_per_forward']):
                        share = int((piece['labels'] != -100).sum()) / total_tokens  # counted on the CPU copy
                        batch = to_device(piece)
                        mean_loss += backward(self.loss(batch), share)
                        del batch
        # A single device sync per update: the loss must be finite before the weights move.
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'],
                                                   error_if_nonfinite=True)
        mean_loss = float(mean_loss)
        if not math.isfinite(mean_loss):
            raise RuntimeError('Loss is not finite')
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        extra = {}
        if rl_stats:
            extra = {key: sum(stats[key] * share for stats, share in rl_stats) for key in rl_stats[0][0]}
        if self.moe_modules:
            from .moe import routing_summary
            extra.update(routing_summary(self.model))
        return mean_loss, float(grad_norm), total_tokens, extra

    # ----- checkpoints ---------------------------------------------------

    def export_model(self, folder):
        """Save model + processor (atomic replace): plain HF format, or student format for students."""
        folder = Path(folder)
        self.model.config.use_cache = True  # inference default in the saved config
        try:
            if self.moe_spec:
                from .moe import save_moe
                save_moe(self.model, self.moe_spec, self.processor, folder)
                return
            if self.student_design:
                from .student import save_student
                save_student(self.model, self.student_design, self.processor, folder)
                return
            temp = folder.with_name(folder.name + '.next')
            if temp.exists():
                shutil.rmtree(temp)
            self.model.save_pretrained(temp, safe_serialization=True)
            self.processor.save_pretrained(temp)
        finally:
            self.model.config.use_cache = False
        if folder.exists():
            shutil.rmtree(folder)
        temp.rename(folder)

    def random_state(self):
        return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if self.device == 'cuda' else None}

    def restore_random_state(self, state):
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'])
        if state['cuda'] is not None and self.device == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda'])

    def save_checkpoint(self, state):
        """Write a complete resumable checkpoint, then point latest.json at it.

        Order matters for crash safety: weights, then trainer.pt, then latest.json,
        then pruning. Until latest.json is replaced, a resume uses the previous checkpoint.
        """
        name = f'step_{self.step:07d}'
        folder = self.run_dir / 'checkpoints' / name
        # Reuse the weights folder only if latest.json already points to it: a second save at
        # the same step (end of epoch). A folder left by a crashed attempt is rewritten,
        # because its weights may not match the current optimizer state.
        if not (self.latest and self.latest['checkpoint'] == f'checkpoints/{name}' and folder.exists()):
            self.export_model(folder)
        trainer_state = {
            'optimizer': self.optimizer.state_dict(),
            'parameter_names': [name for name, _ in self.model.named_parameters()],
            'epoch': self.epoch, 'cursor': self.cursor, 'step': self.step, 'best': self.best,
            'random': self.random_state(),
        }
        torch.save(trainer_state, folder / 'trainer.next')
        (folder / 'trainer.next').replace(folder / 'trainer.pt')

        latest = {'state': state, 'epoch': self.epoch, 'cursor': self.cursor, 'step': self.step,
                  'checkpoint': f'checkpoints/{name}', 'weights_sha256': sha256(folder / 'model.safetensors'),
                  'best': self.best}
        write_json(self.run_dir / 'latest.json', latest)
        self.latest = latest
        self.last_checkpoint_time = time.monotonic()

        # Keep the newest complete checkpoints; also clear temporary folders from crashed saves.
        checkpoints_dir = self.run_dir / 'checkpoints'
        complete = sorted(path for path in checkpoints_dir.iterdir() if path.name.startswith('step_')
                          and '.' not in path.name)
        leftovers = [path for path in checkpoints_dir.iterdir() if path.name.endswith('.next')]
        for old in complete[:-max(1, self.config['keep_checkpoints'])] + leftovers:
            if old != folder:
                shutil.rmtree(old)
        return latest

    # ----- evaluation ----------------------------------------------------

    def evaluate(self, tag):
        """Score Dev without disturbing training (random state and train mode are restored)."""
        from .evaluate import evaluate_on_dev
        config = self.config
        saved_random = self.random_state()
        self.model.config.use_cache = True
        try:
            result = evaluate_on_dev(self.model, self.processor, resolve(config['dev_manifest']),
                                     self.run_dir / 'evaluations' / tag, config['eval_limit'], config.get('eval_beams', 1),
                                     config['eval_max_items'], config['eval_max_padded_seconds'],
                                     self.audio_readers, window_seconds=config.get('eval_window_seconds', 200),
                                     transcribe=self.family.transcribe)
        finally:
            self.model.config.use_cache = False
            self.model.train()
            self.restore_random_state(saved_random)
            gc.collect()
            if self.device == 'cuda':
                torch.cuda.empty_cache()

        # Only compare scores from identical evaluation conditions (subset, windowing, batching).
        contract = self.eval_contract()
        if self.best is not None and self.best.get('contract') != contract:
            # Keep the old best model under its own name; start a new best history.
            kept = self.run_dir / f'best_before_step_{self.step:07d}'
            if (self.run_dir / 'best').exists() and not kept.exists():
                (self.run_dir / 'best').rename(kept)
            self.log({'event': 'eval_contract_changed', 'previous_best': self.best, 'kept_as': kept.name,
                      'contract': contract})
            self.best = None
        improved = self.best is None or result['wer'] < self.best['wer']
        self.log({'event': 'dev_eval', 'tag': tag, 'step': self.step, 'new_best': improved, **result})
        if improved:
            self.best = {'step': self.step, 'tag': tag, 'wer': result['wer'], 'cer': result['cer'], 'contract': contract}
            self.export_model(self.run_dir / 'best')
            write_json(self.run_dir / 'best' / 'best.json', self.best)
        return result

    def eval_contract(self):
        """Everything that changes a Dev score besides the weights."""
        config = self.config
        return {'dev_manifest_sha256': sha256(resolve(config['dev_manifest'])), 'limit': config['eval_limit'],
                'window_seconds': config.get('eval_window_seconds', 200), 'beams': config.get('eval_beams', 1),
                'family': self.family.name,
                'max_items': config['eval_max_items'], 'max_padded_seconds': config['eval_max_padded_seconds']}

    # ----- setup ---------------------------------------------------------

    def setup(self):
        """Load model/optimizer (fresh or resumed) and plan every epoch. Returns the epoch plans."""
        config = self.config
        if config.get('deterministic'):
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
        torch.set_num_threads(config['torch_threads'])
        random.seed(config['seed'])
        np.random.seed(config['seed'])
        torch.manual_seed(config['seed'])

        # The recipe is locked for the life of a run; operational settings may change.
        saved_config = self.run_dir / 'config.json'
        if saved_config.exists():
            new, old = recipe(config), recipe(json.loads(saved_config.read_text()))
            changed = sorted(key for key in new.keys() | old.keys() if new.get(key) != old.get(key))
            if changed:
                raise RuntimeError(f'Recipe keys {changed} differ from {saved_config}. '
                                   'Use a new --run to change the recipe.')
        write_json(saved_config, config)

        # The data order is derived from the manifest, so resuming on other data would be wrong.
        manifest = resolve(config['train_manifest'])
        fingerprint = {'train_manifest': str(manifest), 'sha256': sha256(manifest)}
        if config.get('train_id_list'):
            fingerprint['train_id_list_sha256'] = sha256(resolve(config['train_id_list']))
        fingerprint_path = self.run_dir / 'data_fingerprint.json'
        if fingerprint_path.exists() and json.loads(fingerprint_path.read_text()) != fingerprint:
            raise RuntimeError(f'{manifest} changed since this run started. Use a new --run.')
        write_json(fingerprint_path, fingerprint)

        latest_path = self.run_dir / 'latest.json'
        self.latest = json.loads(latest_path.read_text()) if latest_path.exists() else None
        source = self.run_dir / self.latest['checkpoint'] if self.latest else resolve(config['init'])

        self.model = self.load_model(source)
        self.processor = self.family.load_processor(source)
        from .moe import moe_modules, router_parameters
        self.moe_modules = moe_modules(self.model)
        groups = [{'params': list(self.model.parameters())}]
        if self.moe_modules:
            if config.get('objective', 'sft') == 'rl':
                raise RuntimeError('RL is not implemented for mixture-of-experts models (routing statistics are stale)')
            routers = set(id(p) for p in router_parameters(self.model))
            groups = [{'params': [p for p in self.model.parameters() if id(p) not in routers]},
                      {'params': [p for p in self.model.parameters() if id(p) in routers],
                       'lr_scale': config.get('moe', {}).get('router_lr_multiplier', 1.0)}]
        self.optimizer = BlockSOAP(groups, lr=config['peak_lr'], betas=tuple(config['betas']),
                                   weight_decay=config['weight_decay'], block_size=64,
                                   precondition_frequency=config['precondition_frequency'])
        self.epoch = self.cursor = self.step = 0
        self.best = None
        saved_random = None

        if self.latest or config['init_optimizer']:
            saved = torch.load(source / 'trainer.pt', map_location='cpu', weights_only=False)
            if saved['parameter_names'] != [name for name, _ in self.model.named_parameters()]:
                raise RuntimeError('Saved optimizer state does not match the model parameters')
            self.optimizer.load_state_dict(saved['optimizer'])
            if self.latest:
                if sha256(source / 'model.safetensors') != self.latest['weights_sha256']:
                    raise RuntimeError('Checkpoint weights changed since they were saved')
                self.epoch, self.cursor, self.step = saved['epoch'], saved['cursor'], saved['step']
                self.best = saved['best']
                saved_random = saved['random']
            del saved

        rows = add_target_tokens(read_jsonl(resolve(config['train_manifest'])), self.processor.tokenizer)
        rows = keep_training_fields(rows)
        if config.get('train_id_list'):
            wanted = set(resolve(config['train_id_list']).read_text().split())
            rows = [row for row in rows if row['id'] in wanted]
            if not rows:
                raise RuntimeError('train_id_list matched no recordings in the Train manifest')
        if config.get('max_train_recordings'):
            rows = rows[:config['max_train_recordings']]
        if config['balanced']:
            rows, summary = balance_by_duration(rows, config['seed'], config.get('balance_max_repeats'))
            write_json(self.run_dir / 'balanced_sampling.json', summary)
        if config.get('etiology_oversampling'):
            rows, summary = oversample_by_etiology(rows, config['seed'], config['etiology_oversampling'],
                                                  config.get('oversample_speed_range'))
            write_json(self.run_dir / 'etiology_oversampling.json', summary)
        self.rows = rows
        self.load_helpers()
        # Restore the random state last: building a student-format teacher consumes random numbers.
        if self.latest:
            self.restore_random_state(saved_random)
            self.reconcile_best()
        release_freed_memory()
        return [plan_epoch(rows, config['seed'] + epoch, config['policy']) for epoch in range(config['epochs'])]

    def reconcile_best(self):
        """Prefer best/best.json when it is newer than the best recorded in trainer.pt.

        best.json is written right after the best model's export completes, so it survives a
        crash between that export and the next checkpoint.
        """
        path = self.run_dir / 'best' / 'best.json'
        if path.exists():
            on_disk = json.loads(path.read_text())
            if self.best is None or on_disk['step'] > self.best['step']:
                self.best = on_disk

    def check_helper_fingerprints(self):
        """Refuse to resume if the teacher or RL reference weights changed since the run started."""
        config = self.config
        helpers = {}
        if config.get('teacher'):
            helpers['teacher'] = sha256(resolve(config['teacher']) / 'model.safetensors')
        if config.get('objective', 'sft') == 'rl':
            helpers['rl_reference'] = sha256(resolve(config['init']) / 'model.safetensors')
        path = self.run_dir / 'helper_fingerprint.json'
        if path.exists() and json.loads(path.read_text()) != helpers:
            raise RuntimeError('Teacher or RL reference weights changed since this run started. Use a new --run.')
        write_json(path, helpers)

    def load_helpers(self):
        """Optional frozen models: a distillation teacher, and the RL reference policy."""
        config = self.config
        self.check_helper_fingerprints()
        self.teacher = None
        if config.get('teacher'):
            # BF16 on GPU: the teacher only runs forward passes.
            dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
            self.teacher = self.family.load(resolve(config['teacher']), dtype=dtype).to(self.device).eval()
            for parameter in self.teacher.parameters():
                parameter.requires_grad_(False)
        self.rl = None
        if config.get('objective', 'sft') == 'rl':
            from .rl import RLStep
            dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
            # The reference policy defaults to BF16 to save memory. With deep encoders (Cohere's 48
            # layers) BF16 residual accumulation shifts its log-probabilities by ~0.25 nats/token
            # versus the FP32+autocast policy; that offset cancels in the leave-one-out baseline but
            # hides real drift in the KL readout. "rl": {"reference_dtype": "float32"} removes it.
            if config.get('rl', {}).get('reference_dtype') == 'float32':
                dtype = torch.float32
            reference = self.family.load(resolve(config['init']), dtype=dtype).to(self.device)
            self.rl = RLStep(self.model, reference, self.processor, self.family, config, self.autocast)

    # ----- main loop -----------------------------------------------------

    def fit(self):
        config = self.config
        plans = self.setup()
        if self.latest and self.latest['state'] == 'complete':
            print('Run already complete:', json.dumps(self.latest))
            return self.latest

        total_updates = sum(len(plan) for plan in plans)
        self.log({'event': 'start', 'resumed': bool(self.latest), 'device': self.device, 'code_sha256': code_fingerprint(),
                  'recordings_per_epoch': len(self.rows), 'updates_per_epoch': [len(p) for p in plans],
                  'step': self.step, 'epoch': self.epoch, 'cursor': self.cursor})
        fresh_run = not self.latest  # save_checkpoint() below sets self.latest
        if fresh_run:
            self.save_checkpoint('training')
        self.last_checkpoint_time = time.monotonic()
        deadline = time.monotonic() + self.max_hours * 3600 if self.max_hours else math.inf
        eta_clock = EtaClock()
        gpu_utilization = GpuUtilization()

        # Ctrl-C / SIGTERM: finish the current update, checkpoint, exit. A second signal kills immediately.
        self.stop_requested = False

        def request_stop(signum, frame):
            if self.stop_requested:
                raise KeyboardInterrupt
            self.stop_requested = True
            print(f'Signal {signum}: saving a checkpoint after this update, then exiting.', flush=True)

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)

        with ThreadPoolExecutor(config['audio_readers']) as self.audio_readers, \
                ThreadPoolExecutor(config['feature_workers']) as feature_workers:
            if fresh_run and config['eval_at_start']:
                self.evaluate(f'step_{self.step:07d}')

            while self.epoch < config['epochs']:
                plan = plans[self.epoch]
                # Batches for the next few updates are built in background threads.
                prefetched = {}

                def prefetch(update_index):
                    if update_index < len(plan) and update_index not in prefetched:
                        row_groups = [[self.rows[i] for i in microbatch] for microbatch in plan[update_index]]
                        prefetched[update_index] = [
                            (rows, feature_workers.submit(self.family.make_batch, self.processor, rows, self.audio_readers))
                            for rows in row_groups]

                for index in range(self.cursor, self.cursor + config['prefetch_updates']):
                    prefetch(index)

                while self.cursor < len(plan):
                    started = time.monotonic()
                    futures = prefetched.pop(self.cursor)
                    prefetch(self.cursor + config['prefetch_updates'])

                    updates_done = sum(len(p) for p in plans[:self.epoch]) + self.cursor
                    lr = learning_rate(updates_done, total_updates, config)
                    for group in self.optimizer.param_groups:
                        group['lr'] = lr * group.get('lr_scale', 1.0)

                    row_groups = [rows for rows, _ in futures]
                    cpu_batches = [wait_for_batch(future) for _, future in futures]
                    data_wait = time.monotonic() - started
                    recordings = sum(len(batch['labels']) for batch in cpu_batches)
                    self.set_encoder_frozen(self.step < config.get('freeze_encoder_updates', 0))
                    loss, grad_norm, tokens, extra = self.train_on_update(cpu_batches, row_groups)
                    del cpu_batches
                    self.step += 1
                    self.cursor += 1
                    eta_clock.tick()

                    if self.step % config['log_every'] == 0 or self.cursor == len(plan):
                        eta = eta_clock.report(updates_left_in_epoch=len(plan) - self.cursor,
                                               updates_left_in_run=total_updates - updates_done - 1)
                        self.log({'event': 'update', 'epoch': self.epoch + 1, 'cursor': self.cursor,
                                  'updates_in_epoch': len(plan), 'step': self.step, 'lr': lr, 'loss': loss,
                                  'grad_norm': grad_norm, 'recordings': recordings, 'tokens': tokens,
                                  'data_wait_seconds': round(data_wait, 3),
                                  'update_seconds': round(time.monotonic() - started, 3),
                                  'peak_gpu_gb': (round(torch.cuda.max_memory_allocated() / 1e9, 2)
                                                  if self.device == 'cuda' else None),
                                  **extra, **eta, **gpu_utilization.window()})
                    if self.step % config['eval_every'] == 0:
                        self.evaluate(f'step_{self.step:07d}')
                    if self.stop_requested:
                        return self.save_checkpoint('stopped')
                    if time.monotonic() > deadline:
                        return self.save_checkpoint('time_slice')
                    minutes_since_save = (time.monotonic() - self.last_checkpoint_time) / 60
                    if (self.step % config['checkpoint_every'] == 0
                            or minutes_since_save >= config.get('checkpoint_every_minutes', 10)):
                        self.save_checkpoint('training')

                self.epoch += 1
                self.cursor = 0
                self.save_checkpoint('epoch_complete')
                self.evaluate(f'epoch_{self.epoch:02d}')

        latest = self.save_checkpoint('complete')
        self.log({'event': 'complete', 'best': self.best})
        return latest

    # ----- memory probe --------------------------------------------------

    def probe_memory(self):
        """Run the heaviest microbatches of epoch 1 through forward/backward/step and report peak GPU memory.

        Checks the batch policy before a long run. The optimizer steps on real data, so
        use a throwaway --run folder.
        """
        config = self.config
        plan = self.setup()[0]
        microbatches = [mb for update in plan for mb in update]

        def padded(mb, key):
            if key == 'seconds':
                return len(mb) * max(float(self.rows[i]['duration']) for i in mb)
            if key == 'attention':  # padded rows x longest^2: the encoder's attention matrices (math kernel when padded)
                return 0 if len(mb) == 1 else len(mb) * max(float(self.rows[i]['duration']) for i in mb) ** 2
            if key == 'tokens':
                return len(mb) * max(len(self.rows[i]['tokens']) for i in mb)
            return len(mb)

        heaviest = {key: max(microbatches, key=lambda mb, k=key: padded(mb, k))
                    for key in ('seconds', 'attention', 'tokens', 'items')}
        heaviest['longest_recording'] = max(microbatches, key=lambda mb: max(float(self.rows[i]['duration']) for i in mb))

        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if self.device == 'cuda' else None
        with ThreadPoolExecutor(config['audio_readers']) as readers:
            for name, microbatch in heaviest.items():
                rows = [self.rows[i] for i in microbatch]
                cpu_batch = self.family.make_batch(self.processor, rows, readers)
                if self.device == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                loss, grad_norm, tokens, _ = self.train_on_update([cpu_batch], [rows])
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 1e9 if self.device == 'cuda' else None
                print(json.dumps({'probe': name, 'recordings': len(rows),
                                  'longest_seconds': max(float(r['duration']) for r in rows),
                                  'tokens': tokens, 'loss': round(loss, 4),
                                  'seconds': round(time.monotonic() - started, 2),
                                  'peak_gpu_gb': round(peak, 2) if peak else None,
                                  'gpu_total_gb': round(total_gb, 2) if total_gb else None}), flush=True)

    # ----- throughput benchmark ------------------------------------------

    def benchmark(self, policies, updates=8, skip=2):
        """Measure real training throughput for several batch policies; return one result per policy.

        For each policy: plan an epoch, run `updates` real optimizer updates through the same
        prefetching pipeline as fit(), and ignore the first `skip` (warm-up, cold file cache).
        Reports seconds per update, recordings and audio hours per second, how long the GPU
        waited for data, GPU utilization, and peak GPU memory. Weights change, so use a
        throwaway --run folder.
        """
        config = self.config
        self.setup()
        results = []
        gpu_utilization = GpuUtilization()
        with ThreadPoolExecutor(config['audio_readers']) as readers, \
                ThreadPoolExecutor(config['feature_workers']) as feature_workers:
            for policy in policies:
                plan = plan_epoch(self.rows, config['seed'], {**config['policy'], **policy})[:updates]
                pending = {}

                def submit(index):
                    # Same lookahead as fit(), so a slow data pipeline shows up as data_wait.
                    if index < len(plan):
                        groups = [[self.rows[i] for i in microbatch] for microbatch in plan[index]]
                        pending[index] = [(rows, feature_workers.submit(self.family.make_batch, self.processor, rows, readers))
                                          for rows in groups]

                for index in range(config['prefetch_updates']):
                    submit(index)
                if self.device == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                timings = []
                try:
                    self._benchmark_updates(plan, pending, submit, timings, skip, gpu_utilization)
                except torch.cuda.OutOfMemoryError:
                    self.optimizer.zero_grad(set_to_none=True)
                    pending.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                    result = {'policy': {**config['policy'], **policy}, 'state': 'out_of_memory'}
                    print(json.dumps({'benchmark': result}), flush=True)
                    results.append(result)
                    continue
                seconds = sum(t['seconds'] for t in timings)
                result = {'policy': {**config['policy'], **policy},
                          'seconds_per_update': round(seconds / len(timings), 2),
                          'recordings_per_second': round(sum(t['recordings'] for t in timings) / seconds, 1),
                          'audio_hours_per_hour': round(sum(t['audio_seconds'] for t in timings) / seconds, 1),
                          'data_wait_fraction': round(sum(t['data_wait'] for t in timings) / seconds, 3),
                          'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.device == 'cuda' else None,
                          **gpu_utilization.window()}
                print(json.dumps({'benchmark': result}), flush=True)
                results.append(result)
        gpu_utilization.close()
        return results

    def profile_update(self, batches, row_groups):
        """One update under the torch profiler; prints the operators that take the GPU and CPU time."""
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            self.train_on_update(batches, row_groups)
            torch.cuda.synchronize()
        for sort_by in ('cuda_time_total', 'cpu_time_total'):
            print(json.dumps({'profile_sorted_by': sort_by}), flush=True)
            print(prof.key_averages().table(sort_by=sort_by, row_limit=25, max_name_column_width=70), flush=True)

    def _benchmark_updates(self, plan, pending, submit, timings, skip, gpu_utilization):
        """Run the planned updates for one benchmark policy, appending per-update timings."""
        prefetch = self.config['prefetch_updates']
        for index in range(len(plan)):
            started = time.monotonic()
            futures = pending.pop(index)
            submit(index + prefetch)
            batches = [wait_for_batch(future) for _, future in futures]
            waited = time.monotonic() - started
            if index == skip:
                gpu_utilization.window()  # discard warm-up samples
            if index == skip and self.config.get('profile'):
                self.profile_update(batches, [rows for rows, _ in futures])
            else:
                self.train_on_update(batches, [rows for rows, _ in futures])
            if self.device == 'cuda':
                torch.cuda.synchronize()
            if index >= skip:
                timings.append({'seconds': time.monotonic() - started, 'data_wait': waited,
                                'recordings': sum(len(rows) for rows, _ in futures),
                                'audio_seconds': sum(float(r['duration']) for rows, _ in futures for r in rows)})
            del batches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--max-hours', type=float, default=None,
                        help='save a checkpoint and exit after this many hours; rerun to resume')
    parser.add_argument('--probe-memory', action='store_true',
                        help='only measure peak GPU memory on the heaviest batches')
    args = parser.parse_args()
    trainer = Trainer(json.loads(resolve(args.config).read_text()), resolve(args.run), args.max_hours)
    if args.probe_memory:
        trainer.probe_memory()
    else:
        trainer.fit()


if __name__ == '__main__':
    main()

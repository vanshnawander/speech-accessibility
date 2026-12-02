"""SAPC2 Track 2 `Model` wrapper: NeMo cache-aware streaming FastConformer (hybrid RNN-T/CTC) on CPU.

True incremental processing, greedy decoding only:

  accept_chunk   append audio -> compute only the new log-mel frames (bit-compatible with the
                 offline preprocessor: same pre-emphasis, centred zero-padded STFT, mel, log) ->
                 run `encoder.cache_aware_stream_step` for every complete encoder chunk ->
                 greedy RNN-T (NeMo partial hypotheses) or greedy CTC -> partial callback.
  input_finished flush the remaining frames exactly as NeMo's CacheAwareStreamingAudioBuffer
                 would (short last chunk, keep_all_outputs on the last step) and return the text.

The chunk / pre-encode-cache / drop_extra_pre_encoded logic mirrors
nemo/collections/asr/parts/utils/streaming_utils.py::CacheAwareStreamingAudioBuffer.__iter__, so
the encoder sees exactly the tensors it would see if the whole file were buffered first.

Configuration: runtime.json next to this file, overridden by environment variables
  TRACK2_NEMO_MODEL    path to model.nemo (relative paths resolve against this directory)
  TRACK2_NEMO_CONTEXT  "70,1" or "70,6"   (left,right attention context in 80 ms frames)
  TRACK2_NEMO_HEAD     "rnnt" or "ctc"
  TRACK2_NEMO_THREADS  torch intra-op threads
  TRACK2_NEMO_STATS    optional path; per-utterance compute timings are written there at exit
  TRACK2_NEMO_INT8     "1" = dynamic INT8 quantization of Linear and LSTM layers (CPU speed)
  TRACK2_NEMO_FLUSH_TAIL  "1" = at end of input also encode a tail shorter than one subsampling
                       window (NeMo's buffer silently drops it, losing the last encoder frame for
                       some recordings). Default "0" = exact CacheAwareStreamingAudioBuffer behaviour.
"""
import atexit
import json
import os
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Track 2 is CPU-only; never touch the GPU.

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CHUNK_SECONDS = 0.1  # harness pacing, only used for the backlog statistic


def load_config():
    cfg = json.loads((HERE / 'runtime.json').read_text()) if (HERE / 'runtime.json').exists() else {}
    env = os.environ
    if env.get('TRACK2_NEMO_MODEL'):
        cfg['model_path'] = env['TRACK2_NEMO_MODEL']
    if env.get('TRACK2_NEMO_CONTEXT'):
        cfg['context'] = [int(x) for x in env['TRACK2_NEMO_CONTEXT'].split(',')]
    if env.get('TRACK2_NEMO_HEAD'):
        cfg['head'] = env['TRACK2_NEMO_HEAD']
    if env.get('TRACK2_NEMO_THREADS'):
        cfg['threads'] = int(env['TRACK2_NEMO_THREADS'])
    if env.get('TRACK2_NEMO_FLUSH_TAIL'):
        cfg['flush_short_tail'] = env['TRACK2_NEMO_FLUSH_TAIL'] == '1'
    cfg.setdefault('threads', 1)
    cfg.setdefault('flush_short_tail', False)
    path = Path(cfg['model_path'])
    cfg['model_path'] = str(path if path.is_absolute() else (HERE / path).resolve())
    if cfg['head'] not in ('rnnt', 'ctc'):
        raise ValueError(f"head must be rnnt or ctc, got {cfg['head']}")
    return cfg


def _pair(value, first):
    return value[0 if first else 1] if isinstance(value, (list, tuple)) else value


class Model:
    def __init__(self):
        cfg = load_config()
        torch.set_num_threads(int(cfg['threads']))
        from nemo.collections.asr.models import ASRModel

        t0 = time.perf_counter()
        self.model = ASRModel.restore_from(cfg['model_path'], map_location=torch.device('cpu')).eval()
        self.int8 = os.environ.get('TRACK2_NEMO_INT8') == '1'
        if self.int8:
            # Dynamic INT8: weights of Linear/LSTM layers are stored as int8 and activations are
            # quantized per call (per-tensor, dynamic range). Convolutions stay fp32.
            # Default: encoder only. Quantizing the RNN-T prediction LSTM and joint costs ~3 WER points
            # (bench_int8, 2026-11-15) for almost no speed, while the encoder alone is lossless.
            for name in (os.environ.get('TRACK2_NEMO_INT8_MODULES') or 'encoder').split(','):
                torch.ao.quantization.quantize_dynamic(getattr(self.model, name), {torch.nn.Linear, torch.nn.LSTM},
                                                       dtype=torch.qint8, inplace=True)
        self.load_seconds = time.perf_counter() - t0
        if str(self.model.cfg.preprocessor.normalize).lower() not in ('na', 'none', 'false'):
            raise ValueError('Incremental features need a preprocessor without utterance normalization')
        feat = self.model.preprocessor.featurizer
        feat.dither = 0.0
        feat.pad_to = 0
        if feat.exact_pad or feat.stft_pad_amount is not None or feat.frame_splicing != 1 or not feat.log:
            raise ValueError('Unsupported preprocessor configuration for the incremental frontend')
        self.n_fft, self.hop, self.win = feat.n_fft, feat.hop_length, feat.win_length
        self.preemph = feat.preemph
        self.window = feat.window.to(torch.float)
        self.fb = feat.fb.to(torch.float)
        self.log_guard = feat.log_zero_guard_value_fn(torch.zeros(1))
        if feat.log_zero_guard_type != 'add' or feat.mag_power != 2.0:
            raise ValueError('Unsupported log/mag configuration for the incremental frontend')
        self.n_mels = self.fb.shape[1]
        self.callback = None
        self.keep_features = False  # parity checks set this to collect every emitted frame
        self.stats = []
        self.flush_short_tail = bool(cfg['flush_short_tail'])
        self.stats_path = os.environ.get('TRACK2_NEMO_STATS')
        if self.stats_path:
            atexit.register(self.write_stats)
        self.configure(cfg['context'], cfg['head'])
        self.config = {**cfg, 'torch_threads': torch.get_num_threads(),
                       'torch_interop_threads': torch.get_num_interop_threads(), 'torch': torch.__version__,
                       'cpu_affinity': sorted(os.sched_getaffinity(0)), 'load_seconds': self.load_seconds,
                       'cuda_available': torch.cuda.is_available()}
        # Warm-up so lazy allocations are not charged to the first recording, then drop its statistics.
        self.reset()
        rng = np.random.default_rng(0)
        for _ in range(20):
            self.accept_chunk((rng.standard_normal(1600) * 0.01).astype(np.float32))
        self.input_finished()
        self.stats.clear()
        self.reset()

    # ------------------------------------------------------------------ configuration
    def configure(self, context, head):
        """Select the attention context [left, right] and the decoding head ('rnnt' or 'ctc')."""
        import copy
        from omegaconf import open_dict

        model = self.model
        self.context, self.head = [int(context[0]), int(context[1])], head
        if head == 'rnnt':
            # Greedy only. CUDA-graph decoding is disabled (irrelevant on CPU, and it hung on GPU here).
            dcfg = copy.deepcopy(model.cfg.decoding)
            with open_dict(dcfg):
                dcfg.strategy = 'greedy_batch'
                dcfg.greedy.use_cuda_graph_decoder = False
            model.change_decoding_strategy(decoding_cfg=dcfg, decoder_type='rnnt', verbose=False)
        else:
            self.ctc_blank = model.ctc_decoder.num_classes_with_blank - 1
        model.eval()  # NeMo's transcribe()/strategy changes can leave submodules in training mode.
        model.encoder.set_default_att_context_size(self.context)
        model.encoder.setup_streaming_params()
        self.scfg = model.encoder.streaming_cfg
        self.sampling_frames = model.encoder.pre_encode.get_sampling_frames()
        self.encoder_chunk_seconds = _pair(self.scfg.chunk_size, False) * self.hop / 16000
        self.reset()

    def set_partial_callback(self, callback) -> None:
        self.callback = callback

    # ------------------------------------------------------------------ per-recording state
    def reset(self) -> None:
        self.model.eval()
        self.audio = np.zeros(0, dtype=np.float32)  # retained raw samples
        self.audio_start = 0                         # absolute index of self.audio[0]
        self.total_samples = 0
        self.n_feat = 0                              # log-mel frames emitted so far (absolute count)
        self.feats = torch.zeros(1, self.n_mels, 0)  # retained frames
        self.feat_start = 0                          # absolute index of self.feats[..., 0]
        self.idx = 0                                 # CacheAwareStreamingAudioBuffer.buffer_idx
        self.cache = self.model.encoder.get_initial_cache_state(batch_size=1)
        self.hyps = None                             # RNN-T partial hypotheses
        self.ctc_tokens, self.ctc_prev = [], None
        self.text = ''
        self.finished = False
        self.all_feats = [] if self.keep_features else None
        self.rec = {'accept_ms': [], 'step_ms': [], 'step_audio_frames': [], 'finish_ms': None,
                    'max_backlog_ms': 0.0, 'n_chunks': 0, 't_first': None}

    # ------------------------------------------------------------------ frontend
    def _features(self, final):
        """Append the log-mel frames that became computable; identical to the offline preprocessor."""
        hop, half, total = self.hop, self.n_fft // 2, self.total_samples
        if final:
            end = 1 + total // hop  # NeMo: centred STFT gives 1 + len // hop frames ...
            valid = total // hop    # ... and masks frames >= len // hop to zero.
        else:
            # Frame k is centred at sample k*hop; its (zero-padded) window only weights
            # samples [k*hop - win/2, k*hop + win/2), so it is final once those have arrived.
            end = (total - self.win // 2) // hop + 1 if total >= self.win // 2 else 0
            valid = end
        start = self.n_feat
        if end <= start:
            return
        s0, s1 = start * hop - half, (end - 1) * hop + half  # absolute sample span of the new frames
        a, b = max(s0, 0), min(s1, total)
        seg = torch.zeros(s1 - s0)
        if b > a:
            x = torch.from_numpy(self.audio[a - self.audio_start:b - self.audio_start])
            y = torch.cat((x[:1], x[1:] - self.preemph * x[:-1]))
            if a > 0:  # pre-emphasis needs the sample before the span; the very first sample is kept as is
                y[0] = x[0] - self.preemph * float(self.audio[a - 1 - self.audio_start])
            seg[a - s0:b - s0] = y
        spec = torch.stft(seg[None], n_fft=self.n_fft, hop_length=hop, win_length=self.win, center=False,
                          window=self.window, return_complex=True)
        spec = torch.view_as_real(spec)
        power = torch.sqrt(spec.pow(2).sum(-1)).pow(2.0)
        mel = torch.log(torch.matmul(self.fb, power) + self.log_guard)
        if valid < end:
            mel[:, :, max(valid - start, 0):] = 0.0
        self.feats = torch.cat((self.feats, mel), dim=-1)
        if self.all_feats is not None:
            self.all_feats.append(mel)
        self.n_feat = end
        keep = max(0, end * hop - half - 1)  # earliest sample any later frame (plus pre-emphasis) can need
        if keep > self.audio_start:
            self.audio = self.audio[keep - self.audio_start:]
            self.audio_start = keep

    # ------------------------------------------------------------------ encoder + decoder
    def _drain(self, final):
        """Run every encoder step that CacheAwareStreamingAudioBuffer would yield for the frames so far."""
        cfg, enc = self.scfg, self.model.encoder
        changed = False
        while True:
            first = self.idx == 0
            chunk, shift = _pair(cfg.chunk_size, first), _pair(cfg.shift_size, first)
            if final:
                n_total = self.n_feat
                if self.idx >= n_total:
                    break
                take = min(chunk, n_total - self.idx)
                if take < _pair(self.sampling_frames, first) and not self.flush_short_tail:
                    break  # NeMo's buffer drops a tail shorter than one subsampling window
                keep_all = self.idx + shift >= n_total  # buffer.is_buffer_empty() after this step
            else:
                if self.n_feat - self.idx < chunk:
                    break
                # The file will have at least 1 + total // hop frames; only step when that proves
                # this is not the last chunk, so keep_all_outputs=False is certain to be right.
                if self.idx + shift >= 1 + self.total_samples // self.hop:
                    break
                take, keep_all = chunk, False
            t0 = time.perf_counter()
            lo = self.idx - self.feat_start
            audio_chunk = self.feats[:, :, lo:lo + take]
            if first:
                pre = torch.zeros(1, self.n_mels, _pair(cfg.pre_encode_cache_size, True))
            else:
                size = _pair(cfg.pre_encode_cache_size, False)
                pre = self.feats[:, :, max(lo - size, 0):lo]
                if pre.shape[-1] < size:
                    pre = torch.nn.functional.pad(pre, (size - pre.shape[-1], 0))
            signal = torch.cat((pre, audio_chunk), dim=-1)
            lengths = torch.tensor([signal.shape[-1]])
            encoded, encoded_len, c0, c1, c2 = enc.cache_aware_stream_step(
                processed_signal=signal, processed_signal_length=lengths,
                cache_last_channel=self.cache[0], cache_last_time=self.cache[1],
                cache_last_channel_len=self.cache[2], keep_all_outputs=keep_all,
                drop_extra_pre_encoded=0 if first else cfg.drop_extra_pre_encoded)
            self.cache = (c0, c1, c2)
            n_out = int(encoded_len[0])
            if n_out > 0:
                encoded = encoded[:, :, :n_out]
                if self.head == 'rnnt':
                    out = self.model.decoding.rnnt_decoder_predictions_tensor(
                        encoder_output=encoded, encoded_lengths=torch.tensor([n_out]),
                        return_hypotheses=True, partial_hypotheses=self.hyps)
                    self.hyps = out[0] if isinstance(out, tuple) else out
                else:
                    ids = self.model.ctc_decoder(encoder_output=encoded)[0].argmax(-1).tolist()
                    for k in ids:
                        if k != self.ctc_prev and k != self.ctc_blank:
                            self.ctc_tokens.append(k)
                        self.ctc_prev = k
                changed = True
            self.idx += shift
            drop = self.idx - _pair(cfg.pre_encode_cache_size, False) - self.feat_start
            if drop > 0:
                self.feats = self.feats[:, :, drop:]
                self.feat_start += drop
            self.rec['step_ms'].append((time.perf_counter() - t0) * 1000)
            self.rec['step_audio_frames'].append(take)
        if changed:
            if self.head == 'rnnt':
                text = self.hyps[0].text if self.hyps else ''
            else:
                text = self.model.tokenizer.ids_to_text(self.ctc_tokens)
            text = (text or '').strip()
            if text != self.text:
                self.text = text
                if self.callback is not None and not final:
                    self.callback(text)
        return self.text

    # ------------------------------------------------------------------ Track 2 interface
    @torch.inference_mode()
    def accept_chunk(self, audio_chunk: np.ndarray) -> str:
        t0 = time.perf_counter()
        if self.finished:
            raise RuntimeError('reset() must be called before a new recording')
        rec = self.rec
        if rec['t_first'] is None:
            rec['t_first'] = t0
        # Backlog: how late this chunk is picked up relative to a 100 ms real-time schedule.
        rec['max_backlog_ms'] = max(rec['max_backlog_ms'],
                                    (t0 - rec['t_first'] - rec['n_chunks'] * CHUNK_SECONDS) * 1000)
        rec['n_chunks'] += 1
        samples = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        if len(samples):
            self.audio = np.concatenate((self.audio, samples))
            self.total_samples += len(samples)
            self._features(False)
            self._drain(False)
        rec['accept_ms'].append((time.perf_counter() - t0) * 1000)
        return self.text

    @torch.inference_mode()
    def input_finished(self) -> str:
        if self.finished:
            return self.text
        t0 = time.perf_counter()
        if self.total_samples:
            self._features(True)
            self._drain(True)
        self.finished = True
        rec = self.rec
        rec['finish_ms'] = (time.perf_counter() - t0) * 1000
        self.stats.append({'samples': self.total_samples, 'accept_ms': rec['accept_ms'],
                           'step_ms': rec['step_ms'], 'step_audio_frames': rec['step_audio_frames'],
                           'finish_ms': rec['finish_ms'], 'max_backlog_ms': rec['max_backlog_ms'],
                           'wall_first_to_end_s': time.perf_counter() - (rec['t_first'] or t0)})
        return self.text

    def write_stats(self):
        if not self.stats_path:
            return
        Path(self.stats_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.stats_path).write_text(json.dumps({'config': self.config, 'context': self.context,
                                                     'head': self.head, 'flush_short_tail': self.flush_short_tail,
                                                     'utterances': self.stats}))

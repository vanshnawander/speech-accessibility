"""SAPC2 Track 2 streaming interface for the NeMo cache-aware FastConformer (hybrid RNN-T/CTC,
RNN-T head, greedy decoding), CPU only.

Streaming is the model's own cache-aware mode: audio arrives in 100 ms pieces, log-mel features are
computed on the audio received so far, and every time a full encoder chunk of *complete* feature
frames is available (frames whose STFT window lies entirely inside the received audio) one
`conformer_stream_step` runs with the attention/convolution caches and the previous RNN-T
hypothesis. The chunking follows NeMo's CacheAwareStreamingAudioBuffer exactly (first chunk without
pre-encode cache, later chunks with it), so the output equals NeMo's own streaming decode. The
partial transcript after each step is reported through the callback; input_finished() flushes the
remaining frames.

Files next to this one: model.nemo, optional config.json {"right_frames": 6, "threads": 4}.
Environment variables (optional): SAPC_NEMO_PREFIX (venv from setup.sh), SAPC_NEMO_THREADS,
SAPC_NEMO_RIGHT (lookahead frames: 1 = 160 ms chunks, 6 = 560 ms), SAPC_NEMO_MODEL (path of the
.nemo to load instead of ./model.nemo), SAPC_NEMO_MAMBA=1 (model has the chunked SSM mixer).
"""
import json
import os
import sys
from pathlib import Path

_prefix = Path(os.environ.get('SAPC_NEMO_PREFIX', '/opt/sapc_nemo'))
for _site in sorted((_prefix / 'lib').glob('python*/site-packages')) if _prefix.exists() else []:
    sys.path.insert(0, str(_site))

import numpy as np  # noqa: E402
import torch  # noqa: E402

_HERE = Path(__file__).resolve().parent
_CFG = json.loads((_HERE / 'config.json').read_text()) if (_HERE / 'config.json').exists() else {}
SR = 16000
HOP = 160
WIN_HALF = 256  # n_fft 512, centred STFT: frame t needs samples up to t * 160 + 256


class Model:
    def __init__(self):
        import logging
        logging.getLogger('nemo_logger').setLevel(logging.ERROR)
        from nemo.utils import logging as nlog
        nlog.setLevel(logging.ERROR)
        from nemo.collections.asr.models import ASRModel
        torch.set_num_threads(int(os.environ.get('SAPC_NEMO_THREADS', _CFG.get('threads', 4))))
        torch.set_grad_enabled(False)
        right = int(os.environ.get('SAPC_NEMO_RIGHT', _CFG.get('right_frames', 6)))
        path = Path(os.environ.get('SAPC_NEMO_MODEL') or (_HERE / 'model.nemo'))
        if _CFG.get('mamba') or os.environ.get('SAPC_NEMO_MAMBA') == '1':
            sys.path.insert(0, str(_HERE))
            from mamba_mixer import load_converted
            m = load_converted(str(path))
        else:
            m = ASRModel.restore_from(str(path), map_location='cpu')
        m = m.eval()
        m.preprocessor.featurizer.dither = 0.0
        m.preprocessor.featurizer.pad_to = 0
        if hasattr(m, 'ctc_decoder') and m.cfg.get('aux_ctc') is not None:
            m.change_decoding_strategy(decoder_type='rnnt', verbose=False)
        else:
            m.change_decoding_strategy(verbose=False)
        m.encoder.set_default_att_context_size([70, right])
        m.encoder.setup_streaming_params()
        self.m = m
        cfg = m.encoder.streaming_cfg
        pick = (lambda v, first: (v[0] if first else v[1]) if isinstance(v, list) else v)
        self.chunk = (pick(cfg.chunk_size, True), pick(cfg.chunk_size, False))
        self.shift = (pick(cfg.shift_size, True), pick(cfg.shift_size, False))
        self.pre_cache = (pick(cfg.pre_encode_cache_size, True), pick(cfg.pre_encode_cache_size, False))
        self.drop = cfg.drop_extra_pre_encoded
        self._cb = lambda text: None
        self.reset()

    def set_partial_callback(self, callback):
        self._cb = callback

    def reset(self):
        self.m.eval()  # NeMo's transcribe() can leave dropout on; streaming must run in eval mode
        self.audio = np.zeros(0, dtype=np.float32)
        self.idx = 0          # next feature frame to feed
        self.step = 0
        self.cache = self.m.encoder.get_initial_cache_state(batch_size=1)
        self.prev_hyp = None
        self.prev_pred = None
        self.text = ''

    def _features(self):
        sig = torch.from_numpy(self.audio).unsqueeze(0)
        feats, _ = self.m.preprocessor(input_signal=sig, length=torch.tensor([sig.shape[1]]))
        return feats  # (1, n_mels, T)

    def _run(self, feats, complete_frames, final):
        while True:
            first = self.idx == 0
            size, shift = self.chunk[0 if first else 1], self.shift[0 if first else 1]
            end = self.idx + size
            last = final and end >= feats.shape[-1]
            if not final and end > complete_frames:
                return
            if self.idx >= feats.shape[-1]:
                return
            chunk = feats[:, :, self.idx:end]
            if first:
                pre = torch.zeros((1, feats.shape[1], self.pre_cache[0]), dtype=feats.dtype)
            else:
                start = max(self.idx - self.pre_cache[1], 0)
                pre = feats[:, :, start:self.idx]
                if pre.shape[-1] < self.pre_cache[1]:
                    pad = torch.zeros((1, feats.shape[1], self.pre_cache[1] - pre.shape[-1]), dtype=feats.dtype)
                    pre = torch.cat([pad, pre], dim=-1)
            x = torch.cat([pre, chunk], dim=-1)
            length = torch.tensor([x.shape[-1]])
            with torch.inference_mode():
                (self.prev_pred, texts, c0, c1, c2, self.prev_hyp) = self.m.conformer_stream_step(
                    processed_signal=x, processed_signal_length=length,
                    cache_last_channel=self.cache[0], cache_last_time=self.cache[1],
                    cache_last_channel_len=self.cache[2], keep_all_outputs=last,
                    previous_hypotheses=self.prev_hyp, previous_pred_out=self.prev_pred,
                    drop_extra_pre_encoded=0 if first else self.drop, return_transcription=True)
            self.cache = (c0, c1, c2)
            if texts:
                t = texts[0]
                self.text = getattr(t, 'text', t) if not isinstance(t, str) else t
            self.idx += shift
            self.step += 1
            self._cb(self.text)
            if last:
                return

    def accept_chunk(self, audio_chunk):
        self.audio = np.concatenate([self.audio, np.asarray(audio_chunk, dtype=np.float32).reshape(-1)])
        complete = max((len(self.audio) - WIN_HALF) // HOP + 1, 0)
        need = self.idx + self.chunk[0 if self.idx == 0 else 1]
        if complete >= need:
            self._run(self._features(), complete, final=False)
        return self.text

    def input_finished(self):
        if len(self.audio):
            self._run(self._features(), None, final=True)
        return self.text

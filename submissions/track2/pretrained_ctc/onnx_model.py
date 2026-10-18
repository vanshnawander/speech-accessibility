"""Standalone CPU Track 2 runtime: NumPy frontend, cached ONNX CTC, SentencePiece."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm
from threadpoolctl import threadpool_limits


class Frontend:
    def __init__(self, root, config):
        arrays = np.load(Path(root)/'frontend.npz')
        self.fb = arrays['fb']
        self.window = arrays['window']
        self.config = config
        self.n_fft = config['n_fft']
        self.hop = config['hop']

    def __call__(self, audio):
        y = np.empty_like(audio)
        y[0] = audio[0]
        y[1:] = audio[1:] - np.float32(self.config['preemphasis'])*audio[:-1]
        padded = np.pad(y, (self.n_fft//2,)*2, mode='constant')
        frames = np.lib.stride_tricks.sliding_window_view(padded, self.n_fft)[::self.hop]
        spectrum = np.fft.rfft(frames*self.window[None], axis=-1).astype(np.complex64)
        magnitude = np.sqrt(spectrum.real**2+spectrum.imag**2)
        power = magnitude**np.float32(self.config['mag_power'])
        mel = self.fb @ power.T
        guard = np.float32(self.config['log_guard'])
        if self.config['log_guard_type'] == 'add':
            mel = np.log(mel+guard)
        else:
            mel = np.log(np.maximum(mel, guard))
        mel[:, len(audio)//self.hop:] = self.config['pad_value']
        return mel.astype(np.float32, copy=False)


class Model:
    def __init__(self, root=None):
        root = Path(root) if root else Path(__file__).resolve().parent
        self.config = json.loads((root/'runtime.json').read_text())
        self._blas_threads = threadpool_limits(limits=1)
        self.frontend = Frontend(root, self.config['frontend'])
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.config['threads']
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        self.engines = [ort.InferenceSession(str(root/(name+'.onnx')), options,
                       providers=['CPUExecutionProvider']) for name in ('first', 'next')]
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(root/'tokenizer.model'))
        self.callback = None
        self.reset()

    def set_partial_callback(self, callback):
        if callback is not None and not callable(callback):
            raise TypeError('Expected callback(text) or None')
        self.callback = callback

    def reset(self):
        self.audio = np.empty(0, np.float32)
        self.audio_start = self.total_samples = self.emitted_features = 0
        self.features = None
        self.position = self.steps = 0
        self.cache = [np.zeros(x['shape'], dtype=x['dtype']) for x in self.config['cache']]
        self.previous = self.config['blank']
        self.tokens = []
        self.text = ''
        self.finished = False

    def _features(self, final):
        if not self.total_samples:
            return
        wave = self.audio
        fft, hop = self.frontend.n_fft, self.frontend.hop
        if len(wave) <= fft//2:
            if not final:
                return
            wave = np.pad(wave, (0, fft//2+1-len(wave)))
        features = self.frontend(wave)
        count = self.total_samples//hop if final else max(0, (self.total_samples-fft//2)//hop+1)
        begin, end = self.emitted_features-self.audio_start//hop, count-self.audio_start//hop
        new = features[:, begin:end]
        if new.shape[-1]:
            self.features = new[None] if self.features is None else np.concatenate((self.features,new[None]),axis=-1)
        self.emitted_features = count
        keep_from = max(0, (count-4)*hop)
        drop = keep_from-self.audio_start
        if drop > 0:
            self.audio = self.audio[drop:]
            self.audio_start = keep_from

    def _drain(self, final):
        cfg = self.config['streaming']
        while self.features is not None:
            first = self.steps == 0
            index = 0 if first else 1
            chunk, shift, past = cfg['chunk_size'][index], cfg['shift_size'][index], cfg['pre_encode_cache_size'][index]
            available = self.features.shape[-1]-self.position
            if available <= 0 or (not final and available < chunk):
                break
            take = min(available, chunk)
            history = self.features[:,:,max(0,self.position-past):self.position]
            history = np.pad(history,((0,0),(0,0),(past-history.shape[-1],0)))
            values = np.concatenate((history,self.features[:,:,self.position:self.position+take]),axis=-1)
            values = np.pad(values,((0,0),(0,0),(0,chunk-take)))
            inputs = {'features': values, 'lengths': np.array([take+past],np.int64),
                      'channel': self.cache[0], 'convolution': self.cache[1], 'cache_lengths': self.cache[2]}
            engine = self.engines[index]
            ids, lengths, *self.cache = engine.run(None,{x.name:inputs[x.name] for x in engine.get_inputs()})
            for token in ids[0,:int(lengths[0])].tolist():
                if token != self.config['blank'] and token != self.previous:
                    self.tokens.append(token)
                self.previous = token
            self.steps += 1
            self.position += min(shift,available)
            drop = max(0,self.position-cfg['pre_encode_cache_size'][1])
            if drop:
                self.features = self.features[:,:,drop:]
                self.position -= drop
        text = self.tokenizer.decode_ids(self.tokens).strip()
        if text != self.text:
            self.text = text
            if text and self.callback:
                self.callback(text)
        return self.text

    def accept_chunk(self, audio_chunk):
        if self.finished:
            raise RuntimeError('Reset before a new recording')
        audio = np.asarray(audio_chunk,dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError('Expected finite mono PCM')
        self.audio = np.concatenate((self.audio,audio))
        self.total_samples += len(audio)
        self._features(False)
        return self._drain(False)

    def input_finished(self):
        if not self.finished:
            self._features(True)
            self._drain(True)
            self.finished = True
        return self.text

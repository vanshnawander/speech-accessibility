"""SAPC2 Track 2 streaming interface for fine-tuned Moonshine Tiny (CPU, ONNX Runtime).

Decoding policy
  - Final transcript: one greedy decode of the *whole* recording at input_finished(), with no
    length cap on the audio. Training used whole recordings, and decoding in fixed 20 s pieces
    measured 1.4 WER points worse on Dev-1000.
  - Partial transcripts: frequent near the start (stable first-word latency is what the
    latency metric rewards), rare later. Each partial re-encodes the audio received so far,
    so this schedule keeps the compute spent on partials small in the batch pass, where
    the partial callback is a no-op.
  - Generation budget per decode: 32 + 12 tokens per second of audio (about 3x what speech
    needs), so a long recording is never cut short and a stuck decode still ends.

Speed
  - ONNX Runtime encoder + decoder with key/value cache (exported with optimum).
  - One intra-op thread by default: the batch pass runs several worker processes.
  - Audio chunks are appended to a list and joined only when a decode runs.

Final-decode beam width: read from decoding.json next to this file ({"final_beams": N}),
default 1 (greedy). Partials are always greedy: they only need to be fast. decoding.json may
also set "tokens_per_second" (the generation budget; students with a 1,024-token vocabulary
need about 16 instead of 12).

Environment variables (all optional):
  SAPC_TINY_THREADS          ONNX/torch intra-op threads (default 1)
  SAPC_TINY_EARLY_SECONDS    length of the early, frequent-partial phase (default 4.0)
  SAPC_TINY_EARLY_INTERVAL   seconds between partials in the early phase (default 0.5)
  SAPC_TINY_LATE_INTERVAL    seconds between partials afterwards (default 10.0; every 3 s
                             cost 1.75x more compute on Dev with no accuracy change)
"""
import json
import os
from pathlib import Path
import sys

sites = sorted(Path('/opt/sapc_moonshine_tiny/lib').glob('python*/site-packages'))
if sites:
    if len(sites) != 1:
        raise RuntimeError('Ambiguous submission environment')
    sys.path.insert(0, str(sites[0]))

import numpy as np

SAMPLE_RATE = 16000
MIN_SAMPLES = 1280          # the encoder's minimum input; shorter audio is zero-padded
TOKENS_BASE = 32
TOKENS_PER_SECOND = 12


def _env_float(name, default):
    return float(os.environ.get(name, default))


class Model:
    def __init__(self):
        import onnxruntime as ort
        import torch
        from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
        from transformers import AutoProcessor

        threads = int(os.environ.get('SAPC_TINY_THREADS', '1'))
        torch.set_num_threads(threads)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        folder = Path(__file__).resolve().parent / 'checkpoint'
        self.processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
        self.model = ORTModelForSpeechSeq2Seq.from_pretrained(
            str(folder), provider='CPUExecutionProvider', session_options=options,
            use_cache=True, use_io_binding=False, local_files_only=True)
        self.early_samples = int(_env_float('SAPC_TINY_EARLY_SECONDS', 4.0) * SAMPLE_RATE)
        self.early_interval = int(_env_float('SAPC_TINY_EARLY_INTERVAL', 0.5) * SAMPLE_RATE)
        self.late_interval = int(_env_float('SAPC_TINY_LATE_INTERVAL', 10.0) * SAMPLE_RATE)
        if min(self.early_interval, self.late_interval) < 1600:
            raise ValueError('Partial intervals must be at least one 100 ms chunk')
        settings_path = Path(__file__).resolve().parent / 'decoding.json'
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        self.final_beams = int(os.environ.get('SAPC_TINY_FINAL_BEAMS', settings.get('final_beams', 1)))
        self.tokens_per_second = float(settings.get('tokens_per_second', TOKENS_PER_SECOND))
        self._callback = None
        self.reset()

    # ----- interface -----------------------------------------------------

    def set_partial_callback(self, callback):
        if callback is not None and not callable(callback):
            raise TypeError('Callback must be callable')
        self._callback = callback

    def reset(self):
        self._chunks = []
        self._size = 0
        self._next_partial = self.early_interval
        self._text = ''
        self._finished = False

    def accept_chunk(self, audio_chunk):
        if self._finished:
            raise RuntimeError('Call reset() before a new recording')
        audio = np.asarray(audio_chunk, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError('Expected finite mono float32 audio')
        if len(audio):
            self._chunks.append(audio.copy())
            self._size += len(audio)
        if self._size >= self._next_partial:
            self._publish(self._decode(self._audio()))
            interval = self.early_interval if self._size < self.early_samples else self.late_interval
            self._next_partial = self._size + interval
        return self._text

    def input_finished(self):
        if self._finished:
            return self._text
        self._finished = True
        text = self._decode(self._audio(), beams=self.final_beams) if self._size else ''
        return self._publish(text)

    # ----- internals -----------------------------------------------------

    def _audio(self):
        if len(self._chunks) > 1:
            self._chunks = [np.concatenate(self._chunks)]
        return self._chunks[0] if self._chunks else np.zeros(0, dtype=np.float32)

    def _decode(self, audio, beams=1):
        if len(audio) < MIN_SAMPLES:
            audio = np.pad(audio, (0, MIN_SAMPLES - len(audio)))
        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors='pt')
        limit = int(TOKENS_BASE + self.tokens_per_second * len(audio) / SAMPLE_RATE)
        tokens = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=beams,
                                     length_penalty=1.0, use_cache=True)
        return self.processor.decode(tokens[0], skip_special_tokens=True).strip()

    def _publish(self, text):
        if text != self._text:
            self._text = text
            if text and self._callback is not None:
                self._callback(text)
        return self._text

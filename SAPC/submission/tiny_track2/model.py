"""SAPC2 Track 2 streaming interface for fine-tuned Moonshine Tiny and its students (CPU, ONNX Runtime only).

Nothing but ONNX Runtime, NumPy and the `tokenizers` library is imported at inference time. The
three ONNX graphs exported by optimum (encoder, decoder, decoder with key/value cache) are run
directly, and greedy and beam search are implemented here with the same rules as
transformers 4.57's `generate` (log-softmax scores, 2 x beams candidates per step, finished
beams scored by sum of log-probabilities / generated length, `early_stopping=False`
heuristic), so the transcripts match the ones the PyTorch model produces. An earlier version of
this file imported optimum and transformers; the grader's environment could not import them.

Decoding policy
  - Final transcript: one decode of the *whole* recording at input_finished(), with no length
    cap on the audio. Training used whole recordings, and decoding in fixed 20 s pieces measured
    1.4 WER points worse on Dev-1000.
  - Partial transcripts: frequent near the start (stable first-word latency is what the latency
    metric rewards), rare later. Each partial re-encodes the audio received so far, so this
    schedule keeps the compute spent on partials small in the batch pass, where the partial
    callback is a no-op. Partials are always greedy.
  - Generation budget per decode: 32 + `tokens_per_second` tokens per second of audio (about 3x
    what speech needs), so a long recording is never cut short and a stuck decode still ends.

Settings file: decoding.json next to this file, {"final_beams": N, "tokens_per_second": T}
(defaults 1 and 12; students with a 1,024-token vocabulary use 16).

Environment variables (all optional):
  SAPC_TINY_PREFIX           the virtual environment created by setup.sh (default /opt/sapc_moonshine_tiny)
  SAPC_TINY_THREADS          ONNX Runtime intra-op threads (default 1)
  SAPC_TINY_FINAL_BEAMS      override decoding.json's final beam width
  SAPC_TINY_EARLY_SECONDS    length of the early, frequent-partial phase (default 4.0)
  SAPC_TINY_EARLY_INTERVAL   seconds between partials in the early phase (default 0.5)
  SAPC_TINY_LATE_INTERVAL    seconds between partials afterwards (default 10.0; every 3 s
                             cost 1.75x more compute on Dev with no accuracy change)
"""
import json
import os
from pathlib import Path
import sys

_prefix = Path(os.environ.get('SAPC_TINY_PREFIX', '/opt/sapc_moonshine_tiny'))
_sites = sorted((_prefix / 'lib').glob('python*/site-packages')) if _prefix.exists() else []
if _sites:
    if len(_sites) != 1:
        raise RuntimeError('Ambiguous submission environment: ' + ', '.join(map(str, _sites)))
    sys.path.insert(0, str(_sites[0]))

import numpy as np

SAMPLE_RATE = 16000
MIN_SAMPLES = 1280          # the encoder's minimum input; shorter audio is zero-padded
TOKENS_BASE = 32
TOKENS_PER_SECOND = 12
NEG = -1.0e9                # the "impossible" score transformers uses for empty beam slots


def _env_float(name, default):
    return float(os.environ.get(name, default))


def _log_softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class OnnxSeq2Seq:
    """The exported Moonshine graphs with a key/value cache, plus greedy and beam decoding."""

    def __init__(self, folder, threads):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ['CPUExecutionProvider']
        self.encoder = ort.InferenceSession(str(folder / 'encoder_model.onnx'), options, providers=providers)
        self.decoder = ort.InferenceSession(str(folder / 'decoder_model.onnx'), options, providers=providers)
        self.decoder_with_past = ort.InferenceSession(str(folder / 'decoder_with_past_model.onnx'), options,
                                                      providers=providers)
        self.decoder_outputs = [o.name for o in self.decoder.get_outputs()]
        self.with_past_outputs = [o.name for o in self.decoder_with_past.get_outputs()]
        # Cache tensor names, in the order the with-past graph wants them.
        self.past_names = [i.name for i in self.decoder_with_past.get_inputs() if i.name.startswith('past_key_values.')]
        self.decoder_cache = [n for n in self.past_names if '.decoder.' in n]   # updated every step
        self.encoder_cache = [n for n in self.past_names if '.encoder.' in n]   # computed once per decode
        generation = json.loads((folder / 'generation_config.json').read_text())
        self.start_token = int(generation['decoder_start_token_id'])
        self.eos = int(generation['eos_token_id'])
        self.vocab = int(json.loads((folder / 'config.json').read_text())['vocab_size'])

    def encode(self, audio):
        values = audio[None, :].astype(np.float32)
        mask = np.ones(values.shape, dtype=np.int64)
        hidden = self.encoder.run(None, {'input_values': values, 'attention_mask': mask})[0]
        return hidden, mask

    def _first_step(self, hidden, mask, beams):
        """Decoder on the start token for `beams` identical rows; returns (log-probs, decoder cache, encoder cache)."""
        inputs = {'input_ids': np.full((beams, 1), self.start_token, dtype=np.int64),
                  'encoder_hidden_states': np.repeat(hidden, beams, axis=0),
                  'encoder_attention_mask': np.repeat(mask, beams, axis=0)}
        outputs = dict(zip(self.decoder_outputs, self.decoder.run(None, inputs)))
        present = {name: outputs[name.replace('past_key_values.', 'present.')] for name in self.past_names}
        return _log_softmax(outputs['logits'][:, -1, :].astype(np.float32)), present, inputs

    def _next_step(self, tokens, cache, inputs):
        feed = {'input_ids': tokens.reshape(-1, 1).astype(np.int64), 'encoder_hidden_states': inputs['encoder_hidden_states'],
                'encoder_attention_mask': inputs['encoder_attention_mask'], **cache}
        outputs = dict(zip(self.with_past_outputs, self.decoder_with_past.run(None, feed)))
        for name in self.decoder_cache:
            cache[name] = outputs[name.replace('past_key_values.', 'present.')]
        return _log_softmax(outputs['logits'][:, -1, :].astype(np.float32))

    def greedy(self, hidden, mask, max_new_tokens):
        log_probs, cache, inputs = self._first_step(hidden, mask, 1)
        tokens = []
        while True:
            token = int(log_probs[0].argmax())
            tokens.append(token)
            if token == self.eos or len(tokens) >= max_new_tokens:
                return tokens
            log_probs = self._next_step(np.array([token]), cache, inputs)

    def beam_search(self, hidden, mask, num_beams, max_new_tokens, length_penalty=1.0):
        """transformers 4.57 `_beam_search` with early_stopping=False, do_sample=False, one return sequence."""
        if num_beams == 1:
            return self.greedy(hidden, mask, max_new_tokens)
        keep = 2 * num_beams
        max_length = 1 + max_new_tokens                      # decoder prompt (start token) + new tokens
        running = [[] for _ in range(num_beams)]              # generated tokens per running beam
        running_scores = np.full(num_beams, NEG, dtype=np.float32)
        running_scores[0] = 0.0
        finished, finished_scores = [None] * num_beams, np.full(num_beams, NEG, dtype=np.float32)
        is_finished = np.zeros(num_beams, dtype=bool)
        improvement_possible = True
        log_probs, cache, inputs = self._first_step(hidden, mask, num_beams)
        cur_len = 1
        while True:
            scores = (log_probs + running_scores[:, None]).reshape(-1)             # beams x vocab
            top = np.argpartition(-scores, keep - 1)[:keep]
            top = top[np.argsort(-scores[top], kind='stable')]
            top_scores, beam_of, token_of = scores[top], top // self.vocab, top % self.vocab
            candidates = [running[b] + [int(t)] for b, t in zip(beam_of, token_of)]
            hits_stop = (token_of == self.eos) | (cur_len + 1 >= max_length)
            # Next iteration's running beams: the best `num_beams` candidates that did not stop.
            cont_scores = top_scores + hits_stop * NEG
            order = np.argsort(-cont_scores, kind='stable')[:num_beams]
            # Finished beams: stopped candidates among the top `num_beams`, length-normalized, merged with the old ones.
            final_scores = top_scores / ((cur_len + 1 - 1) ** length_penalty)
            eligible = hits_stop & (np.arange(keep) < num_beams)
            if not improvement_possible:
                eligible[:] = False
            merged_scores = np.concatenate([finished_scores, np.where(eligible, final_scores, NEG)])
            merged = finished + candidates
            merged_finished = np.concatenate([is_finished, eligible])
            best = np.argsort(-merged_scores, kind='stable')[:num_beams]
            finished = [merged[i] for i in best]
            finished_scores, is_finished = merged_scores[best], merged_finished[best]
            # Reorder the cache for the surviving beams and advance.
            beam_index = beam_of[order]
            for name in self.decoder_cache:
                cache[name] = cache[name][beam_index]
            running = [candidates[i] for i in order]
            running_scores = cont_scores[order].astype(np.float32)
            cur_len += 1
            # early_stopping=False heuristic: can the best running beam still beat the worst finished one?
            if improvement_possible:
                best_possible = running_scores[0] / ((cur_len - 1) ** length_penalty)
                worst_finished = finished_scores.min() if is_finished.all() else NEG
                improvement_possible = bool(best_possible > worst_finished)
            if not improvement_possible or hits_stop.all():
                break
            log_probs = self._next_step(np.array([beam[-1] for beam in running]), cache, inputs)
        return finished[0]


class Model:
    def __init__(self):
        from tokenizers import Tokenizer
        threads = int(os.environ.get('SAPC_TINY_THREADS', '1'))
        folder = Path(__file__).resolve().parent / 'checkpoint'
        self.tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        self.model = OnnxSeq2Seq(folder, threads)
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
        hidden, mask = self.model.encode(audio)
        limit = int(TOKENS_BASE + self.tokens_per_second * len(audio) / SAMPLE_RATE)
        tokens = self.model.beam_search(hidden, mask, beams, limit)
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def _publish(self, text):
        if text != self._text:
            self._text = text
            if text and self._callback is not None:
                self._callback(text)
        return self._text

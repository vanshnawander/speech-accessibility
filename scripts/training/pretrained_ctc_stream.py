"""Incremental frontend and native cached encoder for a pure NeMo CTC model.

No utterance-wide feature normalization is permitted. The pretrained model's
frontend uses normalize=NA; centered STFT frames are withheld until their actual
audio context has arrived. Audio and feature histories are pruned after use.
"""
import numpy as np
import torch
from torch.nn import functional as F


class StreamingCTC:
    def __init__(self, model, right_context=1):
        self.model = model.eval()
        if str(model.cfg.preprocessor.normalize).lower() not in ('na', 'none', 'false'):
            raise ValueError('Streaming requires a frontend without utterance normalization')
        model.preprocessor.featurizer.dither = 0.
        model.preprocessor.featurizer.pad_to = 0
        model.encoder.set_default_att_context_size([70, right_context])
        self.callback = None
        self.reset()

    def set_partial_callback(self, callback):
        if callback is not None and not callable(callback):
            raise TypeError('Expected callback(text) or None')
        self.callback = callback

    def reset(self):
        self.audio = torch.empty(0, device=self.model.device)
        self.audio_start = 0
        self.total_samples = 0
        self.emitted_features = 0
        self.feature_buffer = None
        self.feature_position = 0
        self.feature_start = 0
        self.cache = self.model.encoder.get_initial_cache_state(batch_size=1, device=self.model.device)
        self.steps = 0
        self.previous_token = self.model.decoder.num_classes_with_blank - 1
        self.tokens = []
        self.text = ''
        self.finished = False
        self.chunk_compute = []

    def _features(self, final):
        pre = self.model.preprocessor
        fft = pre.featurizer.n_fft
        hop = pre.featurizer.hop_length
        if not self.total_samples:
            return
        # NeMo uses centered, zero-padded STFT. Keep tiny final inputs large
        # enough for feature extraction; actual sample count controls emission.
        wave = self.audio
        if len(wave) <= fft // 2:
            if not final:
                return
            wave = F.pad(wave, (0, fft // 2 + 1 - len(wave)))
        features, _ = pre(input_signal=wave[None], length=torch.tensor([len(wave)], device=wave.device))
        count = self.total_samples // hop if final else max(0, (self.total_samples - fft // 2) // hop + 1)
        begin = self.emitted_features - self.audio_start // hop
        end = count - self.audio_start // hop
        new = features[:, :, begin:end]
        if new.shape[-1]:
            self.feature_buffer = new if self.feature_buffer is None else torch.cat((self.feature_buffer, new), dim=-1)
        self.emitted_features = count
        # Four past hops exceed STFT half-window plus the preemphasis sample.
        keep_from = max(0, (count - 4) * hop)
        drop = keep_from - self.audio_start
        if drop > 0:
            self.audio = self.audio[drop:]
            self.audio_start = keep_from

    def _drain(self, final):
        cfg = self.model.encoder.streaming_cfg
        while self.feature_buffer is not None:
            first = self.steps == 0
            chunk = cfg.chunk_size[0 if first else 1] if isinstance(cfg.chunk_size, (list, tuple)) else cfg.chunk_size
            shift = cfg.shift_size[0 if first else 1] if isinstance(cfg.shift_size, (list, tuple)) else cfg.shift_size
            available = self.feature_buffer.shape[-1] - self.feature_position
            if available <= 0 or (not final and available < chunk):
                break
            take = min(available, chunk)
            past = cfg.pre_encode_cache_size[0 if first else 1] if isinstance(cfg.pre_encode_cache_size, (list, tuple)) else cfg.pre_encode_cache_size
            begin = max(0, self.feature_position - past)
            cache = self.feature_buffer[:, :, begin:self.feature_position]
            missing = past - cache.shape[-1]
            cache = F.pad(cache, (missing, 0))
            values = torch.cat((cache, self.feature_buffer[:, :, self.feature_position:self.feature_position + take]), dim=-1)
            valid = take + past
            if take < chunk:
                values = F.pad(values, (0, chunk - take))
            lengths = torch.tensor([valid], device=values.device)
            last = final and available <= shift
            output = self.model.encoder.cache_aware_stream_step(
                processed_signal=values, processed_signal_length=lengths,
                cache_last_channel=self.cache[0], cache_last_time=self.cache[1], cache_last_channel_len=self.cache[2],
                keep_all_outputs=last, drop_extra_pre_encoded=0 if first else cfg.drop_extra_pre_encoded)
            encoded, encoded_lengths, *self.cache = output
            log_probs = self.model.decoder(encoder_output=encoded)
            blank = self.model.decoder.num_classes_with_blank - 1
            for token in log_probs[0, :int(encoded_lengths[0])].argmax(-1).tolist():
                if token != blank and token != self.previous_token:
                    self.tokens.append(token)
                self.previous_token = token
            self.steps += 1
            self.feature_position += min(shift, available)
            keep = cfg.pre_encode_cache_size[1] if isinstance(cfg.pre_encode_cache_size, (list, tuple)) else cfg.pre_encode_cache_size
            drop = max(0, self.feature_position - keep)
            if drop:
                self.feature_buffer = self.feature_buffer[:, :, drop:]
                self.feature_position -= drop
                self.feature_start += drop
        text = self.model.tokenizer.ids_to_text(self.tokens).strip()
        if text != self.text:
            self.text = text
            if text and self.callback:
                self.callback(text)
        return self.text

    @torch.inference_mode()
    def accept_chunk(self, audio_chunk):
        if self.finished:
            raise RuntimeError('Reset before a new recording')
        samples = np.asarray(audio_chunk, dtype=np.float32)
        if samples.ndim != 1 or not np.isfinite(samples).all():
            raise ValueError('Expected finite mono audio')
        self.total_samples += len(samples)
        self.audio = torch.cat((self.audio, torch.from_numpy(samples.copy()).to(self.audio.device)))
        self._features(False)
        return self._drain(False)

    @torch.inference_mode()
    def input_finished(self):
        if not self.finished:
            self._features(True)
            self._drain(True)
            self.finished = True
        return self.text

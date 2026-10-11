"""SAPC2 Track 2 CPU streaming interface for fine-tuned Moonshine Medium.

The Transformers backend re-decodes a bounded, growing audio window for
partials. It emits real hypotheses as audio arrives and never reads dataset
paths. This is a functional streaming interface, though it does not use the
native Moonshine ONNX incremental encoder.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path


def _prefer_submission_venv():
    """Load the CPU dependencies installed by setup when ingestion uses base Python."""
    root = Path("/opt/sapc_moonshine_venv/lib")
    if root.is_dir():
        sites = sorted(root.glob("python*/site-packages"))
        if len(sites) != 1:
            raise RuntimeError(f"Expected one submission virtualenv, found {sites}")
        sys.path.insert(0, str(sites[0]))


_prefer_submission_venv()

import numpy as np

SAMPLE_RATE = 16000
SEGMENT_SAMPLES = 20 * SAMPLE_RATE
PARTIAL_INTERVAL_SAMPLES = 2 * SAMPLE_RATE


class Model:
    """Competition Track 2 CPU adapter using bounded 20-second windows and growing-window partial hypotheses."""
    def __init__(self):
        """Load packaged Moonshine weights and processor on CPU, configure threads, and initialize stream state."""
        import torch
        from transformers import AutoProcessor, MoonshineStreamingForConditionalGeneration

        self._torch = torch
        threads = int(os.environ.get("SAPC_TORCH_THREADS", "4"))
        if threads < 1:
            raise ValueError("SAPC_TORCH_THREADS must be positive")
        torch.set_num_threads(threads)
        root = Path(__file__).resolve().parent / "checkpoint"
        if not (root / "model.safetensors").is_file():
            raise FileNotFoundError(f"Packaged Moonshine weights missing: {root}")
        self._processor = AutoProcessor.from_pretrained(str(root), local_files_only=True)
        self._model = MoonshineStreamingForConditionalGeneration.from_pretrained(
            str(root), local_files_only=True, dtype=torch.float32,
            attn_implementation="sdpa").eval()
        self._partial_callback = None
        self.reset()

    def set_partial_callback(self, callback) -> None:
        """Register callback(text) for nonempty changed partial hypotheses; None disables notifications."""
        if callback is not None and not callable(callback):
            raise TypeError("Partial callback must be callable or None")
        self._partial_callback = callback

    def reset(self) -> None:
        """Clear all audio and transcript state for a new recording while retaining the registered callback."""
        self._pieces = []
        self._pending = []
        self._pending_samples = 0
        self._last_decoded_samples = -1
        self._window_text = ""
        self._partial_text = ""

    def _decode(self, audio: np.ndarray) -> str:
        """Generate text for the currently available mono 16 kHz audio within the bounded token budget."""
        if len(audio) == 0:
            return ""
        inputs = self._processor(audio, sampling_rate=SAMPLE_RATE,
                                 return_tensors="pt")
        limit = max(24, min(256, math.ceil(len(audio) / SAMPLE_RATE * 10) + 16))
        with self._torch.inference_mode():
            tokens = self._model.generate(**inputs, max_new_tokens=limit)
        return self._processor.decode(tokens[0], skip_special_tokens=True).strip()

    def _current_audio(self) -> np.ndarray:
        """Concatenate only the samples pending in the current bounded decoding window."""
        return np.concatenate(self._pending) if self._pending else np.empty(0, dtype=np.float32)

    def _join(self, tail: str) -> str:
        """Join finalized window transcripts with the current partial text in chronological order."""
        return " ".join(part for part in (*self._pieces, tail) if part).strip()

    def _publish(self, text: str) -> str:
        """Update visible text and call the callback when a nonempty hypothesis changes."""
        if text != self._partial_text:
            self._partial_text = text
            if text and self._partial_callback is not None:
                self._partial_callback(text)
        return self._partial_text

    def accept_chunk(self, audio_chunk: np.ndarray) -> str:
        """Accept mono float32 16 kHz audio and return the current hypothesis.

        The competition normally sends 1600 samples per call. The wrapper also
        handles shorter final chunks and chunks that cross a 20-second window
        boundary. Partial text is regenerated every two seconds of received
        audio and published through the registered callback when it changes.
        Nonfinite or multidimensional input raises ValueError.
        """
        chunk = np.asarray(audio_chunk, dtype=np.float32)
        if chunk.ndim != 1:
            raise ValueError("Audio chunk must be mono and one-dimensional")
        if len(chunk) == 0:
            return self._partial_text
        if not np.isfinite(chunk).all():
            raise ValueError("Audio chunk contains a nonfinite sample")
        self._pending.append(chunk.copy())
        self._pending_samples += len(chunk)
        while self._pending_samples >= SEGMENT_SAMPLES:
            window = self._current_audio()
            finished = window[:SEGMENT_SAMPLES]
            tail = window[SEGMENT_SAMPLES:]
            self._pieces.append(self._decode(finished))
            self._pending = [tail] if len(tail) else []
            self._pending_samples = len(tail)
            self._last_decoded_samples = -1
            self._window_text = ""
            self._publish(self._join(""))
        if self._pending_samples >= PARTIAL_INTERVAL_SAMPLES and (
            self._last_decoded_samples < 0 or
            self._pending_samples - self._last_decoded_samples >= PARTIAL_INTERVAL_SAMPLES
        ):
            self._window_text = self._decode(self._current_audio())
            self._last_decoded_samples = self._pending_samples
            self._publish(self._join(self._window_text))
        return self._partial_text

    def input_finished(self) -> str:
        """Decode any remaining samples and return the complete transcript; repeated calls are idempotent."""
        if self._pending_samples:
            if self._last_decoded_samples != self._pending_samples:
                self._window_text = self._decode(self._current_audio())
            self._pieces.append(self._window_text)
            self._pending = []
            self._pending_samples = 0
            self._last_decoded_samples = -1
            self._window_text = ""
        return self._publish(self._join(""))

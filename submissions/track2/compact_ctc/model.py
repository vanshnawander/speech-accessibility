"""CPU-only cached Conformer-CTC Track 2 adapter. Package compact_ctc.py beside it."""
import os
from pathlib import Path

import numpy as np
import torch

from compact_ctc import TextCodec, load_model


class Model:
    def __init__(self):
        threads = int(os.environ.get("SAPC_TORCH_THREADS", "1"))
        if threads < 1:
            raise ValueError("SAPC_TORCH_THREADS must be positive")
        torch.set_num_threads(threads)
        self.model = load_model(Path(__file__).parent / "checkpoint.pt")
        if os.environ.get("SAPC_CTC_INT8", "0") == "1":
            self.model = torch.ao.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)
        self.callback = None
        self.reset()

    def set_partial_callback(self, callback):
        if callback is not None and not callable(callback):
            raise TypeError("Expected callback(text) or None")
        self.callback = callback

    def reset(self):
        self.stream = self.model.stream()
        self.previous = 0
        self.characters = []
        self.text = ""
        self.finished = False

    def _consume(self, logits):
        for token in logits.argmax(-1).tolist():
            if token and token != self.previous:
                self.characters.append(TextCodec.symbols[token])
            self.previous = token
        text = "".join(self.characters).strip()
        if text != self.text:
            self.text = text
            if text and self.callback is not None:
                self.callback(text)
        return self.text

    def accept_chunk(self, audio_chunk):
        if self.finished:
            raise RuntimeError("Call reset() before sending a new recording")
        array = np.asarray(audio_chunk, dtype=np.float32)
        if array.ndim != 1 or not np.isfinite(array).all():
            raise ValueError("Expected finite mono float32 audio")
        return self._consume(self.stream.accept(torch.from_numpy(array.copy())))

    def input_finished(self):
        if not self.finished:
            self._consume(self.stream.accept(torch.empty(0), final=True))
            self.finished = True
        return self.text

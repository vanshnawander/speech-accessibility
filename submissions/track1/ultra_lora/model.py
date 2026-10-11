"""SAPC2 Track 1 submission wrapper for fine-tuned Parakeet Ultra."""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path


def _prefer_submission_venv() -> None:
    """Prefer the isolated dependency environment installed by setup.sh when it is available."""
    root = Path("/opt/sapc_ultra_venv/lib")
    if root.is_dir():
        paths = sorted(root.glob("python*/site-packages"))
        if len(paths) != 1:
            raise RuntimeError(f"Expected one submission virtualenv, found {paths}")
        sys.path.insert(0, str(paths[0]))


_prefer_submission_venv()

import numpy as np
import torch
from peft import PeftModel
from transformers import (
    ParakeetFeatureExtractor,
    ParakeetForTDT,
    ParakeetProcessor,
    ParakeetTokenizer,
)


class Model:
    """Load one model and transcribe the WAV path supplied by the challenge."""

    def __init__(self) -> None:
        """Load the packaged Parakeet checkpoint and processor on a CUDA GPU with BF16 support."""
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Track 1 requires a CUDA GPU with bfloat16 support")
        folder = Path(__file__).resolve().parent
        base = Path(os.environ.get("SAPC_BASE_MODEL_DIR", folder / "base_model"))
        adapter = Path(os.environ.get("SAPC_ADAPTER_DIR", folder / "adapter"))
        for path in (base / "config.json", base / "model.safetensors",
                     base / "tokenizer.json", adapter / "adapter_config.json",
                     adapter / "adapter_model.safetensors"):
            if not path.is_file():
                raise FileNotFoundError(path)

        backbone = ParakeetForTDT.from_pretrained(
            str(base), local_files_only=True, dtype=torch.bfloat16
        ).to("cuda")
        backbone.generation_config.decoder_start_token_id = backbone.config.blank_token_id
        self.model = PeftModel.from_pretrained(
            backbone, str(adapter), is_trainable=False
        ).eval()
        self.processor = ParakeetProcessor(
            feature_extractor=ParakeetFeatureExtractor(feature_size=128),
            tokenizer=ParakeetTokenizer.from_pretrained(str(base), local_files_only=True),
        )
        self.suppress_tokens = list(range(
            backbone.config.vocab_size,
            backbone.config.vocab_size + len(backbone.config.durations),
        ))

    def predict(self, wav_path: str) -> str:
        """Decode a 16 kHz mono PCM16 WAV into a final transcript using the packaged weights."""
        with wave.open(wav_path, "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"Expected 16 kHz mono PCM16: {wav_path}")
            samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        waveform = samples.astype(np.float32) / 32768.0
        inputs = self.processor(waveform, sampling_rate=16000, return_tensors="pt")
        inputs = inputs.to("cuda").to(dtype=torch.bfloat16)
        with torch.inference_mode():
            result = self.model.generate(**inputs, suppress_tokens=self.suppress_tokens)
        return self.processor.decode(result.sequences[0], skip_special_tokens=True).strip()

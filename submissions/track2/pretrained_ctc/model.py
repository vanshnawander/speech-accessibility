"""Track 2 CPU streaming interface for the adapted FastConformer CTC model."""
import json
from pathlib import Path
import sys

import torch


class Model:
    def __init__(self):
        root = Path(__file__).resolve().parent
        config = json.loads((root / 'runtime.json').read_text())
        from nemo.collections.asr.models import EncDecCTCModelBPE
        sys.path.insert(0, str(root))
        from pretrained_ctc_stream import StreamingCTC
        model = EncDecCTCModelBPE.restore_from(str(root / 'model.nemo'), map_location=torch.device('cpu')).eval()
        torch.set_num_threads(config['threads'])
        self.runtime = StreamingCTC(model, config['right_context'])

    def set_partial_callback(self, callback):
        self.runtime.set_partial_callback(callback)

    def reset(self):
        self.runtime.reset()

    def accept_chunk(self, audio_chunk):
        return self.runtime.accept_chunk(audio_chunk)

    def input_finished(self):
        return self.runtime.input_finished()

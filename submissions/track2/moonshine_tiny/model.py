"""CPU-only Track 2 streaming interface for fine-tuned Moonshine Tiny.

The encoder processes bounded growing windows; the ONNX decoder reuses token
KV caches. This does not claim an incremental audio encoder. Both ingestion
passes run the same decoding policy, with real partial hypotheses.
"""
import os
from pathlib import Path
import sys

sites=sorted(Path('/opt/sapc_moonshine_tiny/lib').glob('python*/site-packages'))
if sites:
    if len(sites)!=1: raise RuntimeError('Ambiguous submission environment')
    sys.path.insert(0,str(sites[0]))

import numpy as np


class Model:
    def __init__(self):
        import onnxruntime as ort
        from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
        from transformers import AutoProcessor
        import torch
        threads=int(os.environ.get('SAPC_TINY_THREADS','1'))
        torch.set_num_threads(threads)
        options=ort.SessionOptions(); options.intra_op_num_threads=threads; options.inter_op_num_threads=1
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        folder=Path(__file__).resolve().parent/'checkpoint'
        self.processor=AutoProcessor.from_pretrained(str(folder),local_files_only=True)
        self.model=ORTModelForSpeechSeq2Seq.from_pretrained(str(folder),provider='CPUExecutionProvider',
                    session_options=options,use_cache=True,use_io_binding=False,local_files_only=True)
        self.window=int(float(os.environ.get('SAPC_TINY_WINDOW_SECONDS','20'))*16000)
        self.interval=int(float(os.environ.get('SAPC_TINY_PARTIAL_SECONDS','2'))*16000)
        if min(self.window,self.interval)<1600 or self.interval>self.window: raise ValueError('Invalid stream policy')
        self._callback=None; self.reset()

    def set_partial_callback(self,callback):
        if callback is not None and not callable(callback): raise TypeError('Callback must be callable')
        self._callback=callback

    def reset(self):
        self._audio=[]; self._size=0; self._decoded_size=-1
        self._pieces=[]; self._tail=''; self._text=''; self._finished=False

    def _decode(self,audio):
        if len(audio)<1280: audio=np.pad(audio,(0,1280-len(audio)))
        inputs=self.processor(audio,sampling_rate=16000,return_tensors='pt')
        limit=max(24,min(512,int(len(audio)/16000*10)+16))
        tokens=self.model.generate(**inputs,max_new_tokens=limit,do_sample=False,num_beams=1,use_cache=True)
        return self.processor.decode(tokens[0],skip_special_tokens=True).strip()

    def _publish(self,tail):
        text=' '.join(piece for piece in (*self._pieces,tail) if piece).strip()
        if text!=self._text:
            self._text=text
            if text and self._callback is not None: self._callback(text)
        return text

    def accept_chunk(self,audio_chunk):
        if self._finished: raise RuntimeError('Call reset before a new recording')
        audio=np.asarray(audio_chunk,dtype=np.float32)
        if audio.ndim!=1 or not np.isfinite(audio).all(): raise ValueError('Expected finite mono audio')
        if not len(audio): return self._text
        self._audio.append(audio.copy()); self._size+=len(audio)
        while self._size>=self.window:
            current=np.concatenate(self._audio)
            self._pieces.append(self._decode(current[:self.window]))
            remainder=current[self.window:]
            self._audio=[remainder] if len(remainder) else []; self._size=len(remainder)
            self._tail=''; self._decoded_size=-1; self._publish('')
        if self._size>=self.interval and self._size-self._decoded_size>=self.interval:
            self._tail=self._decode(np.concatenate(self._audio)); self._decoded_size=self._size
            self._publish(self._tail)
        return self._text

    def input_finished(self):
        if self._finished: return self._text
        if self._size:
            if self._decoded_size!=self._size: self._tail=self._decode(np.concatenate(self._audio))
            self._pieces.append(self._tail)
        self._audio=[]; self._size=0; self._tail=''; self._finished=True
        return self._publish('')

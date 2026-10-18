"""Standalone causal ~1M CTC CPU runtime with NumPy features and cached ONNX."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from threadpoolctl import threadpool_limits
from feature_frontend import Frontend


class Model:
    def __init__(self,root=None):
        root=Path(root) if root else Path(__file__).resolve().parent
        self.config=json.loads((root/'runtime.json').read_text())
        self._blas_threads=threadpool_limits(limits=1)
        self.frontend=Frontend(root,self.config['frontend'])
        options=ort.SessionOptions();options.intra_op_num_threads=self.config['threads'];options.inter_op_num_threads=1
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL;options.log_severity_level=3
        options.add_session_config_entry('optimization.disable_specified_optimizers',
            'LayerNormFusion,SimplifiedLayerNormFusion,SkipLayerNormFusion')
        self.engine=ort.InferenceSession(str(root/'model.onnx'),options,providers=['CPUExecutionProvider'])
        self.callback=None;self.reset()

    def set_partial_callback(self,callback):
        if callback is not None and not callable(callback):raise TypeError('Expected callable or None')
        self.callback=callback

    def reset(self):
        self.audio=np.empty(0,np.float32);self.audio_start=self.total_samples=self.emitted_features=0
        self.features=np.empty((80,0),np.float32)
        self.state=[np.zeros(shape,np.float32) for shape in self.config['state_shapes']]
        self.previous=0;self.tokens=[];self.text='';self.finished=False

    def _features(self,final):
        if not self.total_samples:return
        wave=self.audio;fft=self.frontend.n_fft;hop=self.frontend.hop
        if len(wave)<=fft//2:
            if not final:return
            wave=np.pad(wave,(0,fft//2+1-len(wave)))
        features=self.frontend(wave)
        count=self.total_samples//hop if final else max(0,(self.total_samples-fft//2)//hop+1)
        begin,end=self.emitted_features-self.audio_start//hop,count-self.audio_start//hop
        new=features[:,begin:end]
        if new.shape[-1]:self.features=np.concatenate((self.features,new),axis=-1)
        self.emitted_features=count
        keep_from=max(0,(count-4)*hop);drop=keep_from-self.audio_start
        if drop>0:self.audio=self.audio[drop:];self.audio_start=keep_from

    def _drain(self,final):
        count=self.features.shape[-1] if final else self.features.shape[-1]//2*2
        if count:
            features=self.features[:,:count].T[None].copy();self.features=self.features[:,count:]
            if features.shape[1]%2:features=np.pad(features,((0,0),(0,1),(0,0)))
            values=dict(zip(self.config['input_names'],[features,*self.state]))
            ids,*self.state=self.engine.run(None,{p.name:values[p.name] for p in self.engine.get_inputs()})
            for token in ids[0].tolist():
                if token and token!=self.previous:self.tokens.append(token)
                self.previous=token
        text=''.join(self.config['symbols'][i] for i in self.tokens).strip()
        if text!=self.text:
            self.text=text
            if text and self.callback:self.callback(text)
        return self.text

    def accept_chunk(self,audio_chunk):
        if self.finished:raise RuntimeError('Reset before another recording')
        audio=np.asarray(audio_chunk,dtype=np.float32)
        if audio.ndim!=1 or not np.isfinite(audio).all():raise ValueError('Expected finite mono PCM')
        self.audio=np.concatenate((self.audio,audio));self.total_samples+=len(audio)
        self._features(False);return self._drain(False)

    def input_finished(self):
        if not self.finished:self._features(True);self._drain(True);self.finished=True
        return self.text

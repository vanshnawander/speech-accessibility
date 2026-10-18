"""Fixed-chunk CPU ONNX encoder, preserving the native streaming caches."""
import json
from pathlib import Path
import time

import numpy as np
import torch


class EncoderStep(torch.nn.Module):
    def __init__(self, encoder, first, decoder=None):
        super().__init__()
        self.encoder, self.first = encoder, first
        self.decoder = decoder

    def forward(self, features, lengths, channel, convolution, cache_lengths):
        encoded, lengths, *cache = self.encoder.cache_aware_stream_step(
            processed_signal=features, processed_signal_length=lengths,
            cache_last_channel=channel, cache_last_time=convolution,
            cache_last_channel_len=cache_lengths, keep_all_outputs=True,
            drop_extra_pre_encoded=0 if self.first else self.encoder.streaming_cfg.drop_extra_pre_encoded)
        output = self.decoder(encoder_output=encoded).argmax(-1) if self.decoder is not None else encoded
        return output, lengths, *cache


def session(path, threads=1):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def export(model, folder, context, include_head=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.encoder.set_default_att_context_size([70, context])
    cfg = model.encoder.streaming_cfg
    torch.set_num_threads(1)
    input_names = ['features', 'lengths', 'channel', 'convolution', 'cache_lengths']
    output_names = ['ids' if include_head else 'encoded', 'encoded_lengths', 'next_channel', 'next_convolution', 'next_cache_lengths']
    reports = []
    with torch.inference_mode():
        # Use states reachable through real frontend/encoder calls. Arbitrary
        # Gaussian layer caches can amplify floating-point differences in
        # normalization and do not represent a streaming execution.
        torch.manual_seed(20261017)
        model.preprocessor.featurizer.dither = 0.
        model.preprocessor.featurizer.pad_to = 0
        audio = torch.randn(1, 192000)*.05
        mel, _ = model.preprocessor(input_signal=audio, length=torch.tensor([audio.shape[-1]]))
        cache = model.encoder.get_initial_cache_state(batch_size=1, device=torch.device('cpu'))
        snapshots = [tuple(v.clone() for v in cache)]
        position = 0
        for number in range(71):
            index = 0 if number == 0 else 1
            past, chunk = cfg.pre_encode_cache_size[index], cfg.chunk_size[index]
            values = mel[:, :, max(0, position-past):position+chunk]
            values = torch.nn.functional.pad(values, (max(0, past-position), 0))
            _, _, *cache = EncoderStep(model.encoder, number == 0)(values, torch.tensor([values.shape[-1]]), *cache)
            position += cfg.shift_size[index]
            if number in (4, 70):
                snapshots.append(tuple(v.clone() for v in cache))
        for first in (True, False):
            index = 0 if first else 1
            frames = cfg.chunk_size[index] + cfg.pre_encode_cache_size[index]
            features = mel[:, :, :frames].contiguous()
            lengths = torch.tensor([frames])
            cache = model.encoder.get_initial_cache_state(batch_size=1, device=torch.device('cpu'))
            if not first:
                cache = snapshots[1]
            values = (features, lengths, *cache)
            step = EncoderStep(model.encoder, first, model.decoder if include_head else None).eval()
            name = 'first' if first else 'next'
            path = folder / (name + '.onnx')
            torch.onnx.export(step, values, str(path), opset_version=17, dynamo=False,
                              input_names=input_names, output_names=output_names,
                              do_constant_folding=True)
            engine = session(path)
            max_error = 0.
            cases = 0
            for valid in sorted({frames, max(1, frames-3)}):
                for state in (snapshots[:1] if first else snapshots):
                    candidate = (features, torch.tensor([valid]), *state)
                    expected = step(*candidate)
                    output = engine.run(None, {i.name: dict(zip(input_names, candidate))[i.name].numpy() for i in engine.get_inputs()})
                    for reference, actual in zip(expected, output):
                        torch.testing.assert_close(torch.from_numpy(actual), reference, atol=5e-4, rtol=5e-4)
                        max_error = max(max_error, float((torch.from_numpy(actual)-reference).abs().max()))
                    cases += 1
            reports.append({'stage': name, 'frames': frames, 'bytes': path.stat().st_size, 'max_absolute_error': max_error,
                            'reachable_cache_parity_cases': cases})
            print(json.dumps(reports[-1]), flush=True)
    return {'context': [70, context], 'graphs': reports, 'parity': 'strict valid-length tests with reachable encoder histories'}


class ONNXEncoder(torch.nn.Module):
    def __init__(self, original, folder, context, threads=1):
        super().__init__()
        self.original = original
        self.context = context
        self.engines = {first: session(Path(folder) / (('first' if first else 'next')+'.onnx'), threads) for first in (True, False)}

    @property
    def streaming_cfg(self):
        return self.original.streaming_cfg

    def set_default_att_context_size(self, context):
        if context != [70, self.context]:
            raise ValueError('ONNX graph was exported with a different context')
        self.original.set_default_att_context_size(context)

    def get_initial_cache_state(self, **kwargs):
        return self.original.get_initial_cache_state(**kwargs)

    def cache_aware_stream_step(self, processed_signal, processed_signal_length,
                               cache_last_channel, cache_last_time, cache_last_channel_len,
                               keep_all_outputs=True, drop_extra_pre_encoded=None):
        first = drop_extra_pre_encoded == 0
        engine = self.engines[first]
        values = {'features': processed_signal, 'lengths': processed_signal_length,
                  'channel': cache_last_channel, 'convolution': cache_last_time,
                  'cache_lengths': cache_last_channel_len}
        output = engine.run(None, {p.name: values[p.name].numpy() for p in engine.get_inputs()})
        # Native fixed chunks produce exactly valid_out_len encoded frames;
        # final valid lengths continue to mask padded encoder outputs.
        return tuple(torch.from_numpy(v) for v in output)


def smoke(checkpoint, folder, context=0, quantize=False):
    from nemo.collections.asr.models import EncDecCTCModelBPE
    import glm_asr_nano_dev_worker as official
    from pretrained_ctc_stream import StreamingCTC
    import wave
    model = EncDecCTCModelBPE.restore_from(str(checkpoint), map_location=torch.device('cpu')).eval()
    torch.set_num_threads(1)
    report = export(model, folder, context=context)
    rows = official.manifest_rows(5)
    audios = []
    for row in rows:
        with wave.open(row['audio_filepath'], 'rb') as stream:
            audios.append(np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32)/32768.)
    def measure():
        runtime = StreamingCTC(model, context)
        predictions, times = [], []
        for audio in audios:
            runtime.reset()
            for start in range(0, len(audio), 1600):
                begin = time.perf_counter()
                runtime.accept_chunk(audio[start:start+1600])
                times.append((time.perf_counter()-begin)*1000)
            predictions.append(runtime.input_finished())
        return {'predictions': predictions, 'chunk_p50_ms': float(np.percentile(times,50)),
                'chunk_p95_ms': float(np.percentile(times,95))}
    report['torch'] = measure()
    model.encoder = ONNXEncoder(model.encoder, folder, context=context)
    report['onnx'] = measure()
    if report['torch']['predictions'] != report['onnx']['predictions']:
        raise ValueError('ONNX cached-stream hypotheses differ from Torch')
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantized = Path(folder) / 'int8'
        quantized.mkdir(exist_ok=True)
        for name in ('first', 'next'):
            quantize_dynamic(str(Path(folder)/(name+'.onnx')), str(quantized/(name+'.onnx')),
                             op_types_to_quantize=['MatMul'], per_channel=True,
                             reduce_range=True, weight_type=QuantType.QInt8)
        original = model.encoder.original
        model.encoder = ONNXEncoder(original, quantized, context=context)
        report['int8'] = measure()
        report['int8']['changed_hypotheses'] = sum(a != b for a,b in zip(report['torch']['predictions'], report['int8']['predictions']))
        report['int8']['graph_bytes'] = sum((quantized/(name+'.onnx')).stat().st_size for name in ('first', 'next'))
        report['int8']['scope'] = 'Lossy MatMul quantization; trained-model WER/CER must be measured before deployment'
    report['scope'] = 'Unadapted checkpoint CPU backend preflight; no trained-model accuracy claim'
    return report


def lite_smoke(checkpoint, folder, context=0):
    """Export the CTC head too; verify the standalone NumPy/ORT runtime."""
    import shutil
    import wave
    from nemo.collections.asr.models import EncDecCTCModelBPE
    import glm_asr_nano_dev_worker as official
    from pretrained_ctc_stream import StreamingCTC
    from pretrained_onnx_model import Model as LiteModel, Frontend
    model = EncDecCTCModelBPE.restore_from(str(checkpoint), map_location=torch.device('cpu')).eval()
    torch.set_num_threads(1)
    folder = Path(folder)
    report = export(model, folder, context, include_head=True)
    f = model.preprocessor.featurizer
    if f.stft_pad_amount is not None or f.frame_splicing != 1 or str(f.normalize).lower() not in ('na','none','false'):
        raise ValueError('Standalone frontend does not support this checkpoint configuration')
    window = f.window.cpu().numpy()
    margin = (f.n_fft-len(window))//2
    window = np.pad(window,(margin,f.n_fft-len(window)-margin))
    np.savez(folder/'frontend.npz',fb=f.fb.cpu().numpy()[0],window=window)
    (folder/'tokenizer.model').write_bytes(model.tokenizer.tokenizer.serialized_model_proto())
    cache = model.encoder.get_initial_cache_state(batch_size=1,device=torch.device('cpu'))
    config = {'threads':1,'right_context':context,'blank':model.decoder.num_classes_with_blank-1,
              'streaming':vars(model.encoder.streaming_cfg),
              'cache':[{'shape':list(v.shape),'dtype':str(v.numpy().dtype)} for v in cache],
              'frontend':{'n_fft':f.n_fft,'hop':f.hop_length,'preemphasis':f.preemph,'mag_power':f.mag_power,
                          'log_guard':float(f.log_zero_guard_value_fn(torch.ones(1))),
                          'log_guard_type':f.log_zero_guard_type,'pad_value':f.pad_value}}
    (folder/'runtime.json').write_text(json.dumps(config,indent=2)+'\n')
    shutil.copy2('/app/pretrained_onnx_model.py',folder/'model.py')
    rows = official.manifest_rows(5)
    audios = []
    for row in rows:
        with wave.open(row['audio_filepath'],'rb') as stream:
            audios.append(np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype(np.float32)/32768.)
    frontend = Frontend(folder,config['frontend'])
    errors = []
    with torch.inference_mode():
        for audio in audios:
            reference,length = model.preprocessor(input_signal=torch.from_numpy(audio)[None],length=torch.tensor([len(audio)]))
            actual = frontend(audio)
            expected = reference[0].numpy()
            np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=2e-5)
            errors.append(float(np.max(np.abs(actual-expected))))
    reference = StreamingCTC(model,context)
    lite = LiteModel(folder)
    predictions, times, reference_times = [], [], []
    for audio in audios:
        reference.reset(); lite.reset()
        for start in range(0,len(audio),1600):
            reference_before = time.perf_counter()
            reference.accept_chunk(audio[start:start+1600])
            reference_times.append((time.perf_counter()-reference_before)*1000)
            before = time.perf_counter()
            lite.accept_chunk(audio[start:start+1600])
            times.append((time.perf_counter()-before)*1000)
        expected,actual = reference.input_finished(),lite.input_finished()
        if expected != actual:
            raise ValueError(f'Standalone CTC hypothesis differs: {expected!r} / {actual!r}')
        predictions.append(actual)
    # Check feature history separately with irregular audio chunks too.
    for audio in audios:
        lite.reset()
        saved = lite._drain
        lite._drain = lambda final: ''
        for start in range(0,len(audio),733):
            lite.accept_chunk(audio[start:start+733])
        lite.input_finished()
        np.testing.assert_allclose(lite.features[0],frontend(audio)[:,:len(audio)//f.hop_length],atol=2e-5,rtol=2e-5)
        lite._drain = saved
    report.update({'frontend_max_error':max(errors),'predictions':predictions,
                   'paired_torch_chunk_p50_ms':float(np.percentile(reference_times,50)),
                   'paired_torch_chunk_p95_ms':float(np.percentile(reference_times,95)),
                   'chunk_p50_ms':float(np.percentile(times,50)),'chunk_p95_ms':float(np.percentile(times,95)),
                   'runtime_dependencies':['numpy','onnxruntime','sentencepiece','threadpoolctl'],
                   'scope':'Checkpoint standalone runtime parity; full WER/CER is reported separately'})
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

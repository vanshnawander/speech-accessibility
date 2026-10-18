"""Real silence regression for cached ONNX: normalize fixed log floor safely."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/training'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/evaluation'))
from indra_ctc import IndraCTC
from indra_ctc_cpu_worker import Step,StableLayerNorm


def test_stable_export_norm_matches_native_for_large_offsets(tmp_path):
    ort=pytest.importorskip('onnxruntime');pytest.importorskip('onnx')
    torch.manual_seed(122);native=torch.nn.LayerNorm(80).eval()
    with torch.no_grad():native.weight.uniform_(.5,4.);native.bias.normal_()
    exported=StableLayerNorm(native).eval();path=tmp_path/'stable_norm.onnx'
    x=torch.randn(4,24,80)*.3+16.6
    torch.onnx.export(exported,(x,),str(path),dynamo=False,opset_version=17,
                      input_names=['values'],output_names=['normalized'])
    options=ort.SessionOptions();options.intra_op_num_threads=1
    options.add_session_config_entry('optimization.disable_specified_optimizers',
        'LayerNormFusion,SimplifiedLayerNormFusion,SkipLayerNormFusion')
    engine=ort.InferenceSession(str(path),options)
    with torch.no_grad():
        actual=engine.run(None,{'values':x.numpy()})[0]
        np.testing.assert_allclose(actual,native(x).numpy(),atol=5e-5,rtol=1e-4)


def test_onnx_handles_near_silence_and_dynamic_cached_chunks(tmp_path):
    ort=pytest.importorskip('onnxruntime');pytest.importorskip('onnx')
    torch.set_num_threads(1);torch.manual_seed(17)
    model=IndraCTC().eval();step=Step(model).eval();state=model.initial_state()
    names=['features',*[f'state_{i}' for i in range(len(state))]]
    path=tmp_path/'model.onnx'
    with torch.inference_mode():
        torch.onnx.export(step,(torch.randn(1,10,80),*state),str(path),dynamo=False,opset_version=17,
            input_names=names,output_names=['ids',*[f'next_{i}' for i in range(len(state))]],
            dynamic_axes={'features':{1:'frames'},'ids':{1:'out_frames'}})
        assert not model.training and not any(b.dropout.training for b in model.blocks)
        options=ort.SessionOptions();options.intra_op_num_threads=1;engine=ort.InferenceSession(str(path),options)
        actual_state=[s.numpy() for s in state]
        for count in (2,10,8,24):
            x=torch.full((1,count,80),-16.635532333438686)
            x[:,:,0]+=1e-4
            expected,*state=step(x,*state)
            values=dict(zip(names,[x.numpy(),*actual_state]))
            actual,*actual_state=engine.run(None,{p.name:values[p.name] for p in engine.get_inputs()})
            np.testing.assert_array_equal(actual,expected.numpy())
            for a,b in zip(actual_state,state):np.testing.assert_allclose(a,b.numpy(),atol=2e-4,rtol=1e-4)

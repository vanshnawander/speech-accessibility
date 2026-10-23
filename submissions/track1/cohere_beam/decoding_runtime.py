"""Native Cohere chunk decoding with fresh encoder-output containers per beam run."""
import copy
import time
import torch


def to_device(inputs, start, end):
    return {k: v[start:end].to('cuda', dtype=torch.bfloat16) if v.is_floating_point()
            else v[start:end].to('cuda') for k, v in inputs.items()}


def encode(model, chunk):
    torch.cuda.synchronize()
    started = time.perf_counter()
    output = model.get_encoder()(chunk['input_features'], attention_mask=chunk.get('attention_mask'), return_dict=True)
    torch.cuda.synchronize()
    return output, time.perf_counter() - started


def generate(model, chunk, encoder_output, beams, length_penalty=1.0, maximum=512):
    # HF beam expansion changes fields on ModelOutput. A fresh container avoids
    # carrying the expanded batch into the next greedy/beam condition.
    output = type(encoder_output)(**dict(encoder_output))
    kwargs = {k: v for k, v in chunk.items() if k != 'input_features'}
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = model.generate(**kwargs, encoder_outputs=output, do_sample=False,
                            num_beams=beams, length_penalty=length_penalty,
                            max_new_tokens=maximum, use_cache=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    sequences = result.cpu().tolist()
    del result, output, kwargs
    return sequences, elapsed

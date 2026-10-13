"""Parakeet full-utterance decoding and memory-bounded, exact TDT training loss."""
from pathlib import Path
import json
import shutil
import time


def load_processor(source):
    """Restore the original 128-mel feature extractor and trained tokenizer."""
    from transformers import ParakeetProcessor, ParakeetFeatureExtractor, ParakeetTokenizer
    return ParakeetProcessor(feature_extractor=ParakeetFeatureExtractor(feature_size=128),
                             tokenizer=ParakeetTokenizer.from_pretrained(str(source), local_files_only=True))


def load_model(source):
    """Use FP32 trainable weights, BF16 computation, and encoder recomputation."""
    import torch
    from transformers import ParakeetForTDT
    model = ParakeetForTDT.from_pretrained(str(source), local_files_only=True,
                                          dtype=torch.float32).to('cuda')
    model.generation_config.decoder_start_token_id = model.config.blank_token_id
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def training_mode(model):
    """Keep every weight trainable while freezing BN statistics and encoder dropout."""
    from full_finetune_parakeet import training_mode as stable_training_mode
    stable_training_mode(model)


def collate(processor, rows, pool, pad_token_id, audio=None):
    """Pad features and labels; neither EOS nor padded targets enter TDT alignment."""
    import torch
    import moonshine_streaming_train_worker as common
    audio = common.load_batch_audio(rows, pool) if audio is None else audio
    inputs = processor(audio, sampling_rate=16000, return_tensors='pt',
                       return_attention_mask=True).to('cuda').to(dtype=torch.bfloat16)
    labels = torch.full((len(rows), max(len(r['tokens']) for r in rows)),
                        pad_token_id, device='cuda', dtype=torch.long)
    for i, row in enumerate(rows):
        labels[i, :len(row['tokens'])] = torch.tensor(row['tokens'], device='cuda')
    return inputs, labels


def reduced_loss(model, inputs, labels, checkpoint=True, autocast_enabled=None):
    """Recompute joint chunks in backward and use the audited exact DP backward.

    The objective is mean(-log P(transcript|audio) / target length), matching
    Transformers 5.16.1 TDT reduction='mean'. All waveform frames are retained.
    """
    import torch
    from torch.utils.checkpoint import checkpoint as recompute
    from parakeet_tdt_dp import batched_tdt_loss
    if autocast_enabled is None:
        autocast_enabled = getattr(model, '_tdt_autocast_enabled', True)
    if not autocast_enabled:
        inputs = inputs.to(dtype=torch.float32)
    if getattr(model.config, 'rnnt_reduction', 'mean') != 'mean':
        raise RuntimeError('This worker requires native mean TDT reduction')
    if getattr(model.config, 'sigma', 0.) != 0.:
        raise RuntimeError('Nonzero TDT undernormalization is unsupported')
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=autocast_enabled):
        encoder = model.get_audio_features(**inputs)
        lengths = encoder.attention_mask.sum(-1).tolist()
        targets = (labels != model.config.pad_token_id).sum(-1).tolist()
        start = torch.full((labels.shape[0], 1), model.config.blank_token_id,
                           device=labels.device, dtype=torch.long)
        decoder = model.decoder(torch.cat([start, labels], dim=1), cache=None)
        states = encoder.pooler_output[:, :max(lengths)]

        def probabilities(enc, dec):
            logits = model.joint(encoder_hidden_states=enc[:, :, None, :],
                                 decoder_hidden_states=dec[:, None, :, :]).squeeze(2)
            token = torch.log_softmax(logits[..., :model.config.vocab_size].float(), dim=-1)
            duration = torch.log_softmax(logits[..., model.config.vocab_size:].float(), dim=-1)
            blank = token[..., model.config.blank_token_id]
            selected = token[:, :, :labels.shape[1]].gather(
                -1, labels[:, None, :, None].expand(-1, enc.shape[1], -1, 1)).squeeze(-1)
            return blank, selected, duration

        pieces = []
        for offset in range(0, states.shape[1], 16):
            args = (states[:, offset:offset+16], decoder)
            pieces.append(recompute(probabilities, *args, use_reentrant=False)
                          if checkpoint and torch.is_grad_enabled() else probabilities(*args))
        blank, selected, duration = [torch.cat([part[i] for part in pieces], dim=1) for i in range(3)]
        return batched_tdt_loss(blank, selected, duration, lengths, targets, model.config.durations)


def batch_loss(model, processor, rows, pool, audio=None, checkpoint=True):
    """Compute finite mean TDT NLL for one variable-size microbatch."""
    inputs, labels = collate(processor, rows, pool, model.config.pad_token_id, audio)
    return reduced_loss(model, inputs, labels, checkpoint=checkpoint)


def verify_loss(model, processor, rows):
    """Check reduced loss and joint gradients against native padded-batch TDT."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    # Short real recordings keep the reference joint projection inexpensive.
    rows = sorted(rows, key=lambda r: float(r['duration']))[:2]
    model.eval()
    with ThreadPoolExecutor(max_workers=2) as pool:
        inputs, labels = collate(processor, rows, pool, model.config.pad_token_id)
    autocast_enabled = getattr(model, '_tdt_autocast_enabled', True)
    if not autocast_enabled:
        inputs = inputs.to(dtype=torch.float32)
    start = torch.full((len(rows), 1), model.config.blank_token_id, device='cuda', dtype=torch.long)
    parameter = model.joint.head.weight
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=autocast_enabled):
        native = model(**inputs, labels=labels, decoder_input_ids=torch.cat([start, labels], dim=1),
                       use_decoder_cache=False).loss
    native_grad, = torch.autograd.grad(native, parameter)
    value = float(native.detach())
    del native
    reduced = reduced_loss(model, inputs, labels)
    reduced_grad, = torch.autograd.grad(reduced, parameter)
    error = float((native_grad-reduced_grad).norm() / native_grad.norm().clamp(min=1e-8))
    difference = abs(value-float(reduced.detach()))
    if difference > 2e-4 or not torch.isfinite(reduced_grad).all() or error > .02:
        raise RuntimeError(f'TDT reference mismatch: loss={difference}, gradient={error}')
    print(json.dumps({'event': 'native_tdt_equivalence', 'native_loss': value,
                      'reduced_loss': float(reduced.detach()), 'gradient_relative_error': error}), flush=True)
    del native_grad, reduced_grad, reduced
    torch.cuda.empty_cache()


def save_model(model, location, tokenizer_source):
    """Save complete inference weights, configuration, processor, and tokenizer."""
    pending = location.with_name(location.name + '.pending')
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir(parents=True)
    model.save_pretrained(str(pending), safe_serialization=True)
    load_processor(tokenizer_source).save_pretrained(str(pending))
    if location.exists():
        shutil.rmtree(location)
    pending.rename(location)


def dev_score(model, processor, selected, resolve_path):
    """Score full utterances; no streaming windows or user token cap for Track 1."""
    import torch
    import quick_dev_eval as quick
    import moonshine_streaming_train_worker as common
    from normalizer.text_normalizer_hf import EnglishTextNormalizer
    from normalize_hyp import normalize_text
    normalizer, totals, empty = EnglishTextNormalizer(), [0]*4, 0
    model.eval()
    suppress = list(range(model.config.vocab_size, model.config.vocab_size+len(model.config.durations)))
    with torch.inference_mode():
        for index, row in enumerate(selected, 1):
            audio = common.read_audio(resolve_path(row, 'Dev'))
            inputs = processor(audio, sampling_rate=16000, return_tensors='pt').to('cuda').to(dtype=torch.bfloat16)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                generated = model.generate(**inputs, suppress_tokens=suppress)
            text = processor.decode(generated.sequences[0], skip_special_tokens=True).strip()
            empty += not bool(text)
            refs = [normalizer.norm(row['text'], apply_markup=True, remove_parentheses=flag) for flag in (False, True)]
            hypothesis = normalize_text(text)
            we, wn = quick.score_pair(hypothesis, refs)
            ce, cn = quick.score_pair(hypothesis, refs, chars=True)
            totals = [x+y for x,y in zip(totals, (we,wn,ce,cn))]
            if index % 50 == 0:
                print(json.dumps({'event': 'dev_pass_progress', 'records': index, 'total_records': len(selected)}), flush=True)
    return {'records': len(selected), 'wer': totals[0]/totals[1], 'cer': totals[2]/totals[3],
            'empty_outputs': empty, 'scoring': 'quick dual-reference full utterances; not official SCTK'}

"""The two model families the trainer supports, behind one small interface.

A family knows how to load its model and processor, build a teacher-forcing batch, say which
batch keys feed the encoder, give the decoder prompt that generation starts from, and
transcribe Dev recordings. Everything else (SOAP, RL, distillation, checkpoints, evaluation
bookkeeping) is shared.

  moonshine  Moonshine Tiny/Base and our cut-down students. Raw waveform in; decoder starts
             from a single BOS token; EOS == PAD == 2.
  cohere     Cohere Transcribe (~2B): Parakeet-style encoder on 128-d log-mel features, a
             transformer decoder that starts from a 10-token task prompt
             (<|startoftranscript|><|en|><|pnc|>...); EOS 3, PAD 2, vocab 16,384. Training uses
             whole recordings (one audio chunk each); Dev decoding uses the processor's native
             35 s chunks with 5 s overlap and reassembles the chunk texts.
  granite    IBM Granite Speech (~2.3B): conformer CTC encoder -> Q-Former projector -> Granite
             LLM; a chat prompt with the audio tokens inline, transcript after "ASSISTANT:".
             Vocab 100,353; EOS 100257. The task prompt is configurable (config "task_prompt").

Pick a family with config["family"] (default "moonshine").
"""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import torch

from . import data
from .evaluate import TOKENS_BASE, TOKENS_PER_SECOND, autocast_context, transcribe as moonshine_transcribe

TRAINING_CLIP_SECONDS = 185.0  # longer than any Train recording (180.2 s): one chunk per recording
NATIVE_CLIP_SECONDS = 35.0     # Cohere's shipped inference chunking


def disable_dropout(model):
    """RL scores the sampled transcripts in train mode; sampling and scoring must agree."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    for config in (model.config, getattr(model.config, 'encoder_config', None)):
        for key in list(vars(config)) if config is not None else []:
            if key.endswith('dropout') and isinstance(getattr(config, key), float):
                setattr(config, key, 0.0)


def freeze_batchnorm(model):
    """Keep BatchNorm in eval mode for good: fixed running statistics, frozen affine parameters.

    Small, duration-sorted batches would skew the statistics, and RL needs the same encoder
    output in train and eval mode. Plain `module.eval()` is undone by the next `model.train()`
    (Module.train recurses into children), so each BatchNorm's own `train` is replaced with a
    no-op that keeps it in eval mode.
    """
    import types
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            module.train = types.MethodType(lambda self, mode=True: self, module)
            for parameter in module.parameters():
                parameter.requires_grad_(False)


def checkpoint_layers(layers):
    """Activation checkpointing for a ModuleList whose blocks are not covered by HF's own switch.

    Each block's forward is recomputed in the backward pass instead of keeping its activations,
    trading ~30% more compute in those blocks for their activation memory. Inference is untouched.
    """
    from torch.utils.checkpoint import checkpoint
    for layer in layers:
        original = layer.forward

        def wrapped(*args, _original=original, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_original, *args, use_reentrant=False, **kwargs)
            return _original(*args, **kwargs)
        layer.forward = wrapped


class MoonshineFamily:
    name = 'moonshine'
    encoder_keys = ('input_values', 'attention_mask')

    def load(self, folder, dtype=torch.float32):
        from .student import load_model  # plain HF checkpoints and cut-down students alike
        return load_model(folder, dtype)

    def load_processor(self, folder):
        return data.load_processor(folder)

    def prepare_for_training(self, model):
        disable_dropout(model)

    def make_batch(self, processor, rows, readers):
        return data.make_batch(processor, rows, readers)

    def model_inputs(self, batch):
        return {key: value for key, value in batch.items() if key != 'labels'}

    def prompt(self, batch):
        return torch.full((len(batch['labels']), 1), data.BOS_ID, dtype=torch.long)

    def eos_id(self, model):
        return model.config.eos_token_id

    def encoder_module(self, model):
        return model.model.encoder

    def transcribe(self, model, processor, rows, beams, max_items, max_padded_seconds, readers, log_every,
                   window_seconds):
        return moonshine_transcribe(model, processor, rows, beams, max_items, max_padded_seconds, readers,
                                    log_every, window_seconds)


class CohereFamily:
    name = 'cohere'
    encoder_keys = ('input_features', 'attention_mask')
    eval_clip_seconds = NATIVE_CLIP_SECONDS  # Dev decoding chunk length; set lower to test chunked decoding of long audio

    def load(self, folder, dtype=torch.float32):
        from transformers import CohereAsrForConditionalGeneration
        model = CohereAsrForConditionalGeneration.from_pretrained(str(folder), local_files_only=True, dtype=dtype,
                                                                  attn_implementation='sdpa')
        model.generation_config.max_length = None
        return model

    def load_processor(self, folder):
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
        processor.feature_extractor.max_audio_clip_s = TRAINING_CLIP_SECONDS
        return processor

    def prepare_for_training(self, model):
        disable_dropout(model)
        freeze_batchnorm(model)

    def make_batch(self, processor, rows, readers):
        """Features for whole recordings; decoder input = prompt + target[:-1]; labels on the target only.

        Also keeps 'decoder_prompt' (the prompt per recording) for RL sampling; it is not a
        model input.
        """
        audio = list(readers.map(data.read_audio, rows))
        inputs = processor(audio, sampling_rate=data.SAMPLE_RATE, language='en', punctuation=True, return_tensors='pt')
        chunks = inputs.pop('audio_chunk_index')
        if len(chunks) != len(rows) or any(chunk not in (None, 0) for _, chunk in chunks):
            raise RuntimeError('A training recording was split into several audio chunks')
        prompt = inputs.pop('decoder_input_ids')  # (n, P), identical rows
        pad = processor.tokenizer.pad_token_id
        p = prompt.shape[1]
        width = p - 1 + max(len(row['tokens']) for row in rows)
        decoder = torch.full((len(rows), width), pad, dtype=torch.long)
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, row in enumerate(rows):
            tokens = list(row['tokens'])
            sequence = prompt[i].tolist() + tokens          # prompt, text, EOS
            decoder[i, :len(sequence) - 1] = torch.tensor(sequence[:-1])
            labels[i, p - 1:p - 1 + len(tokens)] = torch.tensor(tokens)
            mask[i, :len(sequence) - 1] = 1
        inputs['attention_mask'] = inputs['attention_mask'].to(torch.uint8)  # restored to int64 on the device
        return {**inputs, 'decoder_input_ids': decoder, 'decoder_attention_mask': mask, 'labels': labels,
                'decoder_prompt': prompt}

    def model_inputs(self, batch):
        return {key: value for key, value in batch.items() if key not in ('labels', 'decoder_prompt')}

    def prompt(self, batch):
        return batch['decoder_prompt']

    def eos_id(self, model):
        return model.config.eos_token_id

    def encoder_module(self, model):
        return model.get_encoder()

    @torch.inference_mode()
    def transcribe(self, model, processor, rows, beams, max_items, max_padded_seconds, readers, log_every,
                   window_seconds=None):
        """Native 35 s chunking with overlap; chunk texts are reassembled per recording."""
        device = next(model.parameters()).device
        model.eval()
        eos = model.config.eos_token_id
        own_readers = readers is None
        readers = readers or ThreadPoolExecutor(32)
        saved_clip = processor.feature_extractor.max_audio_clip_s
        processor.feature_extractor.max_audio_clip_s = self.eval_clip_seconds
        ordered = sorted(range(len(rows)), key=lambda i: rows[i]['duration'])
        batches, current, seconds = [], [], 0.0
        for i in ordered:
            if current and (len(current) >= max(1, max_items // beams) or seconds + rows[i]['duration'] > max_padded_seconds):
                batches.append(current)
                current, seconds = [], 0.0
            current.append(i)
            seconds += rows[i]['duration']
        if current:
            batches.append(current)
        texts, capped = [''] * len(rows), [False] * len(rows)
        started, done = time.monotonic(), 0
        try:
            for batch in batches:
                audio = list(readers.map(data.read_audio, [rows[i] for i in batch]))
                inputs = processor(audio, sampling_rate=data.SAMPLE_RATE, language='en', punctuation=True,
                                   return_tensors='pt')
                chunks = inputs.pop('audio_chunk_index')
                inputs = inputs.to(device)
                limit = int(TOKENS_BASE + TOKENS_PER_SECOND * self.eval_clip_seconds)
                with autocast_context():
                    output = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=beams,
                                            length_penalty=1.0, use_cache=True)
                prompt_width = inputs['decoder_input_ids'].shape[1]
                chunk_texts = processor.tokenizer.batch_decode(output, skip_special_tokens=True)
                unfinished = [not bool((sequence[prompt_width:] == eos).any()) for sequence in output]
                parts = [[] for _ in batch]
                for (sample, chunk), text, flag in zip(chunks, chunk_texts, unfinished):
                    parts[sample].append((-1 if chunk is None else chunk, text.strip()))
                    capped[batch[sample]] |= flag
                for sample, pieces in enumerate(parts):
                    texts[batch[sample]] = ' '.join(text for _, text in sorted(pieces) if text)
                done += len(batch)
                if log_every and (done // log_every > (done - len(batch)) // log_every or done == len(rows)):
                    print(json.dumps({'event': 'transcribe', 'recordings_done': done, 'recordings': len(rows),
                                      'seconds': round(time.monotonic() - started, 1)}), flush=True)
        finally:
            processor.feature_extractor.max_audio_clip_s = saved_clip
            if own_readers:
                readers.shutdown()
        return texts, capped


class GraniteFamily:
    """IBM Granite Speech (conformer CTC encoder -> window Q-Former projector -> Granite LLM).

    The LLM reads a chat prompt in which the single <|audio|> token is expanded to one token per
    projected audio frame (10 per second); the transcript follows "ASSISTANT:". Training uses the
    same prompt, with the target appended and the loss on the target tokens only. Whole
    recordings always (block attention inside the encoder, 16k-position LLM).
    """
    name = 'granite'
    encoder_keys = ('input_features', 'input_features_mask')
    task_prompt = 'transcribe the speech with proper punctuation and capitalization.'  # model card's ASR prompt

    def load(self, folder, dtype=torch.float32):
        from transformers import GraniteSpeechForConditionalGeneration
        # The Q-Former projector has no SDPA kernel in transformers 5.7; keep SDPA for the LLM when the
        # per-submodel form is accepted, otherwise fall back to eager attention everywhere.
        try:
            model = GraniteSpeechForConditionalGeneration.from_pretrained(
                str(folder), local_files_only=True, dtype=dtype,
                attn_implementation={'text_config': 'sdpa', 'encoder_config': 'eager', 'projector_config': 'eager'})
        except (ValueError, TypeError, KeyError):
            model = GraniteSpeechForConditionalGeneration.from_pretrained(str(folder), local_files_only=True, dtype=dtype,
                                                                          attn_implementation='eager')
        model.generation_config.max_length = None
        return model

    def load_processor(self, folder):
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(str(folder), local_files_only=True)

    def prepare_for_training(self, model):
        disable_dropout(model)

    def prompt_text(self, processor):
        """The chat-formatted prompt; the model's own template is 'USER: ...\\n ASSISTANT:'."""
        # Written out rather than via apply_chat_template: the staged folder's template resolution
        # differs between transformers versions, and the format is fixed by the model card.
        return f'USER: <|audio|>{self.task_prompt}\n ASSISTANT:'

    def make_batch(self, processor, rows, readers):
        """input_ids = prompt (audio tokens expanded) + target[:-1]; labels on the target only (right padding)."""
        audio = [torch.from_numpy(a) for a in readers.map(data.read_audio, rows)]
        prompt = self.prompt_text(processor)
        inputs = processor([prompt] * len(rows), audio, padding=False)
        pad = processor.tokenizer.pad_token_id
        sequences = [list(ids) + list(row['tokens']) for ids, row in zip(inputs['input_ids'], rows)]  # prompt, text, EOS
        width = max(len(sequence) for sequence in sequences) - 1
        input_ids = torch.full((len(rows), width), pad, dtype=torch.long)
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, (sequence, prompt_ids) in enumerate(zip(sequences, inputs['input_ids'])):
            p = len(prompt_ids)
            input_ids[i, :len(sequence) - 1] = torch.tensor(sequence[:-1])
            labels[i, p - 1:len(sequence) - 1] = torch.tensor(sequence[p:])
            mask[i, :len(sequence) - 1] = 1
        return {'input_ids': input_ids, 'attention_mask': mask, 'input_features': inputs['input_features'],
                'input_features_mask': inputs['input_features_mask'], 'labels': labels}

    def model_inputs(self, batch):
        return {key: value for key, value in batch.items() if key != 'labels'}

    def prompt(self, batch):
        raise NotImplementedError('RL sampling is not implemented for the Granite family (prompts vary in length)')

    def eos_id(self, model):
        return model.config.text_config.eos_token_id

    def encoder_module(self, model):
        return model.encoder

    @torch.inference_mode()
    def transcribe(self, model, processor, rows, beams, max_items, max_padded_seconds, readers, log_every,
                   window_seconds=None):
        """Batched greedy/beam generation on whole recordings; prompts are left-padded."""
        device = next(model.parameters()).device
        model.eval()
        eos = self.eos_id(model)
        own_readers = readers is None
        readers = readers or ThreadPoolExecutor(32)
        tokenizer = processor.tokenizer
        saved_side, tokenizer.padding_side = tokenizer.padding_side, 'left'
        prompt = self.prompt_text(processor)
        ordered = sorted(range(len(rows)), key=lambda i: rows[i]['duration'])
        batches, current, seconds = [], [], 0.0
        for i in ordered:
            if current and (len(current) >= max(1, max_items // beams) or seconds + rows[i]['duration'] > max_padded_seconds):
                batches.append(current)
                current, seconds = [], 0.0
            current.append(i)
            seconds += rows[i]['duration']
        if current:
            batches.append(current)
        texts, capped = [''] * len(rows), [False] * len(rows)
        started, done = time.monotonic(), 0
        try:
            for batch in batches:
                audio = [torch.from_numpy(a) for a in readers.map(data.read_audio, [rows[i] for i in batch])]
                inputs = processor([prompt] * len(batch), audio, padding=True, return_tensors='pt').to(device)
                limit = int(TOKENS_BASE + TOKENS_PER_SECOND * max(rows[i]['duration'] for i in batch))
                with autocast_context():
                    output = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=beams,
                                            length_penalty=1.0, use_cache=True)
                new_tokens = output[:, inputs['input_ids'].shape[1]:]
                for i, tokens, text in zip(batch, new_tokens, tokenizer.batch_decode(new_tokens, skip_special_tokens=True)):
                    texts[i] = text.strip()
                    capped[i] = not bool((tokens == eos).any())
                done += len(batch)
                if log_every and (done // log_every > (done - len(batch)) // log_every or done == len(rows)):
                    print(json.dumps({'event': 'transcribe', 'recordings_done': done, 'recordings': len(rows),
                                      'seconds': round(time.monotonic() - started, 1)}), flush=True)
        finally:
            tokenizer.padding_side = saved_side
            if own_readers:
                readers.shutdown()
        return texts, capped


FAMILIES = {'moonshine': MoonshineFamily(), 'cohere': CohereFamily(), 'granite': GraniteFamily()}


def by_name(name):
    if name not in FAMILIES:
        raise ValueError(f'Unknown model family {name!r}; choose from {sorted(FAMILIES)}')
    return FAMILIES[name]

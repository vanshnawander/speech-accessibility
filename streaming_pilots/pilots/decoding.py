"""Model-agnostic decoding switch for NeMo ASR models.

Hybrid RNN-T/CTC models (our 114M FastConformer) take change_decoding_strategy(decoder_type=...);
pure RNN-T models (e.g. nvidia/nemotron-speech-streaming-en-0.6b, EncDecRNNTBPEModel) do not accept
that argument and have no CTC head. Every script goes through set_decoding() so both work.
"""


def is_hybrid(model):
    return hasattr(model, 'ctc_decoder') and model.cfg.get('aux_ctc') is not None


def heads_of(model, wanted=('rnnt', 'ctc')):
    """The requested heads that this model actually has."""
    return [h for h in wanted if h == 'rnnt' or (h == 'ctc' and is_hybrid(model))]


def set_decoding(model, head='rnnt', decoding_cfg=None, verbose=False):
    if is_hybrid(model):
        model.change_decoding_strategy(decoding_cfg=decoding_cfg, decoder_type=head, verbose=verbose)
    else:
        if head != 'rnnt':
            raise ValueError(f'{type(model).__name__} has no {head} head')
        model.change_decoding_strategy(decoding_cfg=decoding_cfg, verbose=verbose)

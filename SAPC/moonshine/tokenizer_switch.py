"""A small tokenizer for the sub-10M students, and the embedding transplant into it.

    python -m moonshine.tokenizer_switch --size 1024 --out runs/tokenizers/bpe1024

Why: Moonshine's 32,768-token vocabulary costs vocab x width parameters (9.4M in Tiny).
Below ~10M even a low-rank table is too big, so the ladder switches once to a small
byte-level BPE tokenizer. Byte-level means every string, including words never seen in
Train (5% of Dev tokens), can still be spelled out from bytes.

The special token IDs match Moonshine: 0 <unk>, 1 <s> (decoder start), 2 </s> (EOS = PAD).

Embedding transplant (used by student.py when a cut changes the vocabulary): each new
token's embedding is the mean of the parent's embeddings for the same text, tokenized
the parent's way. So the student starts with embeddings it already "understands"
instead of random ones.
"""
import argparse
from pathlib import Path

import torch

from .data import read_jsonl, resolve, write_json

SPECIAL_TOKENS = ['<unk>', '<s>', '</s>']  # IDs 0, 1, 2, as in Moonshine


def train_tokenizer(texts, size):
    """Train a byte-level BPE tokenizer with `size` tokens (including the 3 special ones)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tokenizer = Tokenizer(models.BPE(unk_token='<unk>'))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=size, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tokenizer.train_from_iterator(texts, trainer)
    wrapped = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='<unk>', bos_token='<s>',
                                      eos_token='</s>', pad_token='</s>')
    for name, expected in (('unk', 0), ('bos', 1), ('eos', 2), ('pad', 2)):
        if getattr(wrapped, f'{name}_token_id') != expected:
            raise RuntimeError(f'{name} token must have ID {expected}')
    return wrapped


def byte_level_decoder():
    """Map each byte-level BPE character back to its raw byte (inverse of GPT-2's bytes_to_unicode)."""
    printable = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    characters = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            characters.append(256 + extra)
            extra += 1
    return {chr(character): byte for byte, character in zip(printable, characters)}


@torch.no_grad()
def transplant_embeddings(parent_table, parent_tokenizer, new_tokenizer):
    """New vocab x width table, initialized from the parent's embeddings.

    Each new token's raw bytes are recovered from its byte-level string. If those bytes are
    valid UTF-8 text, the token gets the mean parent embedding of that text (tokenized the
    parent's way). Otherwise it is a fragment of a multi-byte character, and gets the mean of
    the parent's byte-fallback embeddings <0xNN> for its bytes. (Decoding such a fragment as
    text would give the same replacement character for 128 different tokens.)
    """
    width = parent_table.shape[1]
    table = torch.zeros(len(new_tokenizer), width)
    fallback = parent_table.mean(dim=0)
    to_byte = byte_level_decoder()
    parent_vocab = parent_tokenizer.get_vocab()
    for new_id in range(len(new_tokenizer)):
        if new_id < len(SPECIAL_TOKENS):
            table[new_id] = parent_table[new_id]  # <unk>, <s>, </s> share IDs with the parent
            continue
        raw = bytes(to_byte[c] for c in new_tokenizer.convert_ids_to_tokens(new_id))
        try:
            text = raw.decode('utf-8')
            parent_ids = parent_tokenizer(text, add_special_tokens=False)['input_ids']
        except UnicodeDecodeError:
            parent_ids = [parent_vocab[f'<0x{byte:02X}>'] for byte in raw]
        table[new_id] = parent_table[parent_ids].mean(dim=0) if parent_ids else fallback
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--manifest', type=Path, default=Path('manifests/train.jsonl'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    texts = [row['target'] for row in read_jsonl(resolve(args.manifest))]
    tokenizer = train_tokenizer(texts, args.size)
    out = resolve(args.out)
    tokenizer.save_pretrained(out)

    # How much longer do targets get with the small vocabulary? (Decoder steps cost CPU time.)
    sample = texts[::50]
    tokens = sum(len(ids) for ids in tokenizer(sample, add_special_tokens=False)['input_ids'])
    words = sum(len(text.split()) for text in sample)
    roundtrip = sum(tokenizer.decode(tokenizer(t, add_special_tokens=False)['input_ids']) == t for t in sample)
    report = {'size': len(tokenizer), 'tokens_per_word': tokens / words,
              'exact_roundtrip_fraction': roundtrip / len(sample)}
    write_json(out / 'report.json', report)
    print(report)


if __name__ == '__main__':
    main()

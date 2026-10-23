"""English native chunk reassembly, including entirely empty transcriptions."""


def reassemble_english(texts, chunk_index):
    if len(texts) != len(chunk_index) or not chunk_index:
        raise ValueError('Decoded text must match every native audio chunk')
    grouped = [[] for _ in range(max(index for index, _ in chunk_index) + 1)]
    for (sample, chunk), text in zip(chunk_index, texts):
        if not isinstance(text, str):
            raise TypeError('Expected decoded text strings')
        grouped[sample].append((-1 if chunk is None else chunk, text))
    return [' '.join(text.strip() for _, text in sorted(parts) if text.strip())
            for parts in grouped]

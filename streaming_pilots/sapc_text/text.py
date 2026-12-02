"""Text handling: training targets, official normalization, and quick WER/CER scoring.

Three kinds of text appear in this project:

  raw transcript  What the annotator wrote, e.g. "#dis\nI [laughs] w- want (uh) tea."
                  It may contain markup: [noise], (disfluency), {w: ...}, cut-off words "w-".
  target          What the model is trained to output: the raw transcript with markup
                  removed, but casing and punctuation kept. E.g. "I want uh tea."
  normalized ref  What the model is scored against: lowercase, no punctuation, numbers
                  spelled out, produced by the official competition normalizer.
                  Every recording has two: ref1 keeps disfluencies, ref2 drops them.
                  A hypothesis is scored against whichever ref it matches better.
"""
import re

from rapidfuzz.distance import Levenshtein

from .normalizer.text_normalizer_hf import EnglishTextNormalizer

_normalizer = None


def get_normalizer():
    """The official normalizer is slow to construct, so build it once."""
    global _normalizer
    if _normalizer is None:
        _normalizer = EnglishTextNormalizer()
    return _normalizer


# ---------------------------------------------------------------------------
# Raw transcript -> training target
# ---------------------------------------------------------------------------

def clean_transcript(raw):
    """Mirror SAPC-template/utils/manifest.py: drop a leading '#dis' line and all newlines."""
    text = re.sub(r'^#dis\s*\n', '', raw or '', count=1)
    return text.replace('\n', '')


def training_target(raw):
    """Turn a raw transcript into a cased, punctuated training target.

    Returns None when the markup can't be resolved into plain text; the caller then
    falls back to the normalized reference. This is the target recipe the step-8541
    checkpoint was trained with.
    """
    text = re.sub(r'^#dis\s*', '', raw.strip())

    # Unintelligible / unknown-word markup: no trustworthy text to learn from.
    if re.search(r'\{\s*[wu]\s*:|\bunk\b', text, re.IGNORECASE):
        return None

    # [laughs], [noise], ... are non-speech events: remove them.
    text = re.sub(r'\[[^\]]*\]', ' ', text)

    # (uh) or {x: word}: keep the spoken words, drop an optional "label:" prefix.
    def keep_inner_words(match):
        return re.sub(r'^\s*[A-Za-z]+:\s*', '', match[1])
    text = re.sub(r'\(([^(){}]*)\)', keep_inner_words, text)
    text = re.sub(r'\{([^(){}]*)\}', keep_inner_words, text)

    # Cut-off partial words such as "w-" are dropped.
    text = re.sub(r'\b\w+-(?=\s|$)', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # Anything still bracketed means nested/unbalanced markup we did not handle.
    if not text or any(c in text for c in '{}[]()#'):
        return None
    return text


# ---------------------------------------------------------------------------
# Official normalization (same calls as SAPC-template/utils/normalize_*.py)
# ---------------------------------------------------------------------------

def normalize_references(raw):
    """Return (ref1, ref2): with and without disfluencies."""
    normalizer = get_normalizer()
    ref1 = normalizer.norm(raw, apply_markup=True, remove_parentheses=False)
    ref2 = normalizer.norm(raw, apply_markup=True, remove_parentheses=True)
    return ref1, ref2


def normalize_hypothesis(text, max_words=512, max_word_chars=64):
    """Normalize model output; very long outputs and words are truncated as in the official scorer."""
    words = get_normalizer().norm(text, apply_markup=False).split()
    words = words[:max_words]
    return ' '.join(word[:max_word_chars] for word in words)


# ---------------------------------------------------------------------------
# Quick scoring
# ---------------------------------------------------------------------------

def best_reference_errors(hypothesis, references, characters=False):
    """Edit errors against the best-matching reference, and that reference's length.

    Both inputs must already be normalized. Errors are capped at the reference length
    (so one runaway hypothesis can't dominate), empty references are skipped, and
    references tied for the best error rate are averaged.

    Summing errors and lengths over a dataset gives WER (words) or CER (characters).
    This is a quick approximation for training feedback; official numbers come from
    SCTK via SAPC-template/evaluate.sh. Measured gap on Dev-1000: about 0.05 points.
    """
    candidates = []  # (error rate, errors, reference length)
    for reference in references:
        hyp_units = list(hypothesis) if characters else hypothesis.split()
        ref_units = list(reference) if characters else reference.split()
        if not ref_units:
            continue
        errors = min(Levenshtein.distance(hyp_units, ref_units), len(ref_units))
        candidates.append((errors / len(ref_units), errors, len(ref_units)))
    if not candidates:
        return 0, 0
    best_rate = min(rate for rate, _, _ in candidates)
    tied = [c for c in candidates if c[0] == best_rate]
    errors = sum(c[1] for c in tied) / len(tied)
    length = sum(c[2] for c in tied) / len(tied)
    return errors, length

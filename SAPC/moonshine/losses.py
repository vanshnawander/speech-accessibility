"""Token-level losses for teacher forcing and distillation, computed in low-memory chunks.

The vocabulary has 32,768 entries, so FP32 softmax buffers for a whole batch are large.
Both losses work on 128 positions at a time and recompute each chunk's softmax during
backward instead of storing it. Positions labelled -100 are ignored.
"""
import torch
from torch.utils.checkpoint import checkpoint as recompute_in_backward

CHUNK = 128


def _chunked_sum(function, *tensors):
    """Sum function(*chunks) over CHUNK-position slices of flattened (positions, ...) tensors."""
    positions = tensors[0].shape[0]
    total = tensors[0].new_zeros((), dtype=torch.float32)
    needs_grad = torch.is_grad_enabled() and tensors[0].requires_grad
    for start in range(0, positions, CHUNK):
        pieces = [t[start:start + CHUNK] for t in tensors]
        if needs_grad:
            total = total + recompute_in_backward(function, *pieces, use_reentrant=False)
        else:
            total = total + function(*pieces)
    return total


def cross_entropy(logits, labels):
    """Mean token cross-entropy against the reference labels, in FP32."""
    if logits.shape[:-1] != labels.shape:
        raise ValueError('Logits and labels are misaligned')
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = labels.reshape(-1)
    valid = (flat_labels != -100).sum()
    if not valid:
        raise ValueError('No valid target tokens')

    def chunk_loss(x, y):
        return torch.nn.functional.cross_entropy(x.float(), y, ignore_index=-100, reduction='sum')

    return _chunked_sum(chunk_loss, flat_logits, flat_labels) / valid


def distillation(student_logits, teacher_logits, labels, temperature=1.0):
    """Mean token KL(teacher || student) at a temperature, over positions with a valid label.

    Both models see the same teacher-forced decoder inputs, so their next-token
    distributions are compared position by position. Multiplying by T^2 keeps the
    gradient scale independent of the temperature (Hinton et al., 2015).
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError('Student and teacher logits differ in shape (different vocabularies?)')
    vocab = student_logits.shape[-1]
    flat_student = student_logits.reshape(-1, vocab)
    flat_teacher = teacher_logits.reshape(-1, vocab)
    mask = (labels.reshape(-1) != -100).float()
    valid = mask.sum()
    if not valid:
        raise ValueError('No valid target tokens')

    def chunk_loss(student, teacher, keep):
        log_p_student = torch.log_softmax(student.float() / temperature, dim=-1)
        log_p_teacher = torch.log_softmax(teacher.float() / temperature, dim=-1)
        kl = (log_p_teacher.exp() * (log_p_teacher - log_p_student)).sum(dim=-1)
        return (kl * keep).sum()

    return _chunked_sum(chunk_loss, flat_student, flat_teacher, mask) * temperature ** 2 / valid


def selected_token_logprobs(logits, tokens):
    """log p(token) at every position, without materializing a full FP32 log-softmax.

    logits: (batch, positions, vocab); tokens: (batch, positions). Used by RL to score
    sampled transcripts; each chunk's softmax is recomputed during backward.
    """
    if logits.shape[:-1] != tokens.shape:
        raise ValueError('Logits and tokens are misaligned')
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_tokens = tokens.reshape(-1)

    def chunk_logprobs(x, y):
        x = x.float()
        return x.gather(1, y[:, None]).squeeze(1) - torch.logsumexp(x, dim=-1)

    pieces = []
    needs_grad = torch.is_grad_enabled() and flat_logits.requires_grad
    for start in range(0, len(flat_tokens), CHUNK):
        x, y = flat_logits[start:start + CHUNK], flat_tokens[start:start + CHUNK]
        pieces.append(recompute_in_backward(chunk_logprobs, x, y, use_reentrant=False) if needs_grad
                      else chunk_logprobs(x, y))
    return torch.cat(pieces).reshape(tokens.shape)

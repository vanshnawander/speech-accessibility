"""Token-level losses for teacher forcing and distillation, computed in low-memory chunks.

The vocabulary has 32,768 entries, so FP32 softmax buffers for a whole batch are large.
Both losses work on 128 positions at a time and recompute each chunk's softmax during
backward instead of storing it. Positions labelled -100 are ignored.

stable=True selects the log-space forms of Barron, Gnanapragasam & Tschannen, "A Fix for
Softmax and Cross-Entropy" (arXiv 2610.31642, 2026). The standard forms form 1 + e^-m with
m the target's logit margin, so once m exceeds ~16.6 in FP32 the target gradient rounds to
exactly 0 while the other gradients stay positive (Softmax Collapse); and distillation
subtracts two separately rounded softmaxes, leaving a gradient when student == teacher
(Softmax Cancellation). The stable forms never add 1 to e^-m and compute q - p from the
logit difference.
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


def _margin_to_others(x, target):
    """Logit margin m = x_t - logsumexp_{j != t} x_j, for rows x (FP32) and target indices t.

    The target slot is excluded rather than shifted to x_t - x_t, so x_t reaches m only
    through the differences x_j - x_t and its gradient is exactly minus the sum of the others.
    """
    is_target = torch.zeros_like(x, dtype=torch.bool).scatter_(1, target[:, None], True)
    others = (x - x.gather(1, target[:, None])).masked_fill(is_target, float('-inf'))
    return -torch.logsumexp(others, dim=-1)


def stable_target_nll(x, target):
    """-log softmax(x)[t] = softplus(-m), accurate down to exponent underflow (paper Eq. 6)."""
    return torch.nn.functional.softplus(-_margin_to_others(x, target))


def stable_log_softmax(x):
    """log softmax(x) with the argmax entry kept apart from the other exponentials (paper Eq. 5)."""
    top = x.argmax(dim=-1)
    is_top = torch.zeros_like(x, dtype=torch.bool).scatter_(1, top[:, None], True)
    shifted = (x - x.gather(1, top[:, None])).masked_fill(is_top, 0.0)
    margin = -torch.logsumexp(shifted.masked_fill(is_top, float('-inf')), dim=-1, keepdim=True)
    return shifted - torch.nn.functional.softplus(-margin)


def stable_kl_with_gradient(student, teacher, keep):
    """Sum over rows of keep * KL(softmax(teacher) || softmax(student)), with the paper's gradient.

    The value is the ordinary KL. Its gradient with respect to the student logits is q - p,
    computed from the logit difference delta = student - teacher with expm1/log1p (paper Eq. 9)
    so that it stays accurate as delta -> 0 and is exactly 0 at delta = 0; a final correction
    makes each row sum to 0. The gradient is attached with the stop-gradient identity
    value + sum(g * (x - detach(x))), whose forward value is the KL and whose backward is g.
    """
    with torch.no_grad():
        log_q = stable_log_softmax(student)
        log_p = stable_log_softmax(teacher)
        p, q = log_p.exp(), log_q.exp()
        delta = student - teacher
        centered = delta - (p * delta).sum(dim=-1, keepdim=True)
        log_ratio = centered - torch.log1p((p * torch.expm1(centered)).sum(dim=-1, keepdim=True))
        difference = p * torch.expm1(log_ratio)  # q - p
        gradient = difference - q * difference.sum(dim=-1, keepdim=True)  # rows sum to 0
        gradient = gradient * keep[:, None]
        kl = (p * (log_p - log_q)).sum(dim=-1) * keep
    return kl.sum() + (gradient * (student - student.detach())).sum()


def cross_entropy(logits, labels, stable=False):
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

    def stable_chunk_loss(x, y):
        keep = y != -100
        return (stable_target_nll(x.float(), y.clamp(min=0)) * keep).sum()

    return _chunked_sum(stable_chunk_loss if stable else chunk_loss, flat_logits, flat_labels) / valid


def distillation(student_logits, teacher_logits, labels, temperature=1.0, stable=False):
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

    def stable_chunk_loss(student, teacher, keep):
        return stable_kl_with_gradient(student.float() / temperature, teacher.float() / temperature, keep)

    return _chunked_sum(stable_chunk_loss if stable else chunk_loss,
                        flat_student, flat_teacher, mask) * temperature ** 2 / valid


def selected_token_logprobs(logits, tokens, stable=False):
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
        if stable:
            return -stable_target_nll(x, y)
        return x.gather(1, y[:, None]).squeeze(1) - torch.logsumexp(x, dim=-1)

    pieces = []
    needs_grad = torch.is_grad_enabled() and flat_logits.requires_grad
    for start in range(0, len(flat_tokens), CHUNK):
        x, y = flat_logits[start:start + CHUNK], flat_tokens[start:start + CHUNK]
        pieces.append(recompute_in_backward(chunk_logprobs, x, y, use_reentrant=False) if needs_grad
                      else chunk_logprobs(x, y))
    return torch.cat(pieces).reshape(tokens.shape)

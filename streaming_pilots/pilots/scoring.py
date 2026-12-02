"""Quick WER/CER against SAPC's two normalized references (within ~0.05 points of SCTK)."""
from sapc_text.text import best_reference_errors, normalize_hypothesis


def score(rows, hypotheses):
    """rows: manifest rows with 'refs'; hypotheses: raw model strings, same order."""
    w_err = w_len = c_err = c_len = 0.0
    per_row = []
    for row, raw in zip(rows, hypotheses):
        hyp = normalize_hypothesis(raw or '')
        we, wl = best_reference_errors(hyp, row['refs'])
        ce, cl = best_reference_errors(hyp, row['refs'], characters=True)
        w_err += we; w_len += wl; c_err += ce; c_len += cl
        per_row.append({'id': row['id'], 'etiology': row.get('etiology'), 'hyp': hyp,
                        'word_errors': we, 'words': wl, 'char_errors': ce, 'chars': cl})
    return {'wer': 100 * w_err / max(w_len, 1), 'cer': 100 * c_err / max(c_len, 1)}, per_row


def by_group(per_row, key='etiology', errors='word_errors', total='words'):
    """Error rate per group; errors/total = 'char_errors'/'chars' gives CER per group."""
    groups = {}
    for r in per_row:
        g = groups.setdefault(r[key] or 'unknown', [0.0, 0.0])
        g[0] += r[errors]; g[1] += r[total]
    return {k: round(100 * e / max(n, 1), 2) for k, (e, n) in sorted(groups.items())}

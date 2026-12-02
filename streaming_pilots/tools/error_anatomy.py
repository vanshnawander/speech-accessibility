"""Full-Dev error anatomy of one model (per-utterance outputs of pilots.p2_eval_sets):
edit types (deletion / substitution / insertion), empty outputs, utterances above 50% WER, sentences
also present in Train vs unseen sentences, short (<= 2 word) prompts, and per-speaker WER spread,
each per etiology. Usage: python tools/error_anatomy.py FULLDEV_DIR OUT.json
"""
import collections
import json
import statistics as st
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein as L

SP = Path(__file__).resolve().parents[1]
MAN = Path.home() / 'Documents/speech-accessibility/SAPC/manifests/dev.jsonl'
TRAIN = SP / 'ada_mirror' / 'train_texts.json'


def main():
    fd, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows_f = next((fd / 'configs').glob('*_sapc_full_dev_rnnt_L70_R6.jsonl'))
    man = {}
    for line in MAN.open():
        r = json.loads(line)
        man[r['id']] = r
    train = set(json.loads(TRAIN.read_text())) if TRAIN.exists() else set()
    E = collections.defaultdict(collections.Counter)
    spk = collections.defaultdict(lambda: [0.0, 0.0])
    for line in rows_f.open():
        r = json.loads(line)
        m = man[r['id']]
        e = r['etiology']
        c = E[e]
        c['err'] += r['word_errors']
        c['w'] += r['words']
        c['n'] += 1
        if not r['hyp'].strip():
            c['empty'] += 1
            c['empty_err'] += r['word_errors']
        ref = (m.get('refs') or [m['text']])[0]
        seen = ref.lower().strip() in train
        c['seen_err' if seen else 'unseen_err'] += r['word_errors']
        c['seen_w' if seen else 'unseen_w'] += r['words']
        if r['words'] <= 2:
            c['short_err'] += r['word_errors']
            c['short_w'] += r['words']
        for op in L.editops(ref.split(), r['hyp'].split()):
            c[op.tag] += 1
        if r['words'] and r['word_errors'] / r['words'] > 0.5:
            c['bad_err'] += r['word_errors']
        s = spk[(e, m['speaker'])]
        s[0] += r['word_errors']
        s[1] += r['words']
    tot = collections.Counter()
    for c in E.values():
        tot.update(c)
    E['All'] = tot
    pct = lambda a, b: round(100 * a / b, 2) if b else None  # noqa: E731
    res = {}
    for e, c in E.items():
        ops = c['delete'] + c['replace'] + c['insert']
        res[e] = {'wer': pct(c['err'], c['w']), 'utterances': c['n'], 'empty_pct_utts': pct(c['empty'], c['n']),
                  'empty_share_of_errors': pct(c['empty_err'], c['err']), 'over50_share_of_errors': pct(c['bad_err'], c['err']),
                  'seen_sentence_wer': pct(c['seen_err'], c['seen_w']), 'unseen_sentence_wer': pct(c['unseen_err'], c['unseen_w']),
                  'seen_word_share': pct(c['seen_w'], c['w']), 'short_prompt_wer': pct(c['short_err'], c['short_w']),
                  'deletion_share': pct(c['delete'], ops), 'substitution_share': pct(c['replace'], ops),
                  'insertion_share': pct(c['insert'], ops)}
    by = collections.defaultdict(list)
    for (e, _), (a, b) in spk.items():
        if b:
            by[e].append(100 * a / b)
    speakers = {}
    for e, v in by.items():
        v.sort()
        speakers[e] = {'speakers': len(v), 'median': round(st.median(v), 1), 'p90': round(v[int(0.9 * (len(v) - 1))], 1),
                       'max': round(v[-1], 1), 'all': [round(x, 1) for x in v]}
    out.write_text(json.dumps({'model_dir': fd.name, 'by_etiology': res, 'speakers': speakers}, indent=1))
    print(json.dumps(res['All']))


if __name__ == '__main__':
    main()

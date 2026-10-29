"""Error analysis of Dev predictions: where does a model fail, and how?

    python -m moonshine.analyze --predictions runs/from_modal/cohere_step1000/evaluations/dev1000/predictions.csv \
        --name cohere_step1000 [--predictions ... --name ...]      # several models -> comparison tables

For each model, per recording: official hypothesis normalization, then word-level edit
operations (substitutions, deletions, insertions) against whichever of the two references
matches better. Reports:
  - WER and CER overall, by duration bucket, by etiology, by speaker (distribution);
  - the share of all errors each duration bucket contributes (where to spend effort);
  - error types; empty outputs; length ratio outliers (runaway or truncated transcripts);
  - most frequent substitution pairs, deleted words and inserted words;
  - the worst recordings, with reference and hypothesis.

Two WER figures appear. "WER" caps each recording's errors at its reference length, like the
quick scorer and (approximately) the official SCTK score. "Diagnostic WER" is uncapped, so
one runaway transcript counts all of its insertions; the error-type breakdown uses it.

Output: runs/analysis/<name>/report.md and analysis.json; with several models, a comparison.md.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from .data import SAPC_DIR, read_jsonl, resolve, write_json
from .text import normalize_hypothesis

DURATION_EDGES = [(0, 1, '<=1s'), (1, 2, '1-2s'), (2, 3, '2-3s'), (3, 5, '3-5s'), (5, 8, '5-8s'), (8, 12, '8-12s'),
                  (12, 20, '12-20s'), (20, 35, '20-35s'), (35, 1e9, '>35s')]


def duration_bucket(seconds):
    return next(label for low, high, label in DURATION_EDGES if low < seconds <= high)


def score_recording(hypothesis_text, references):
    """Word edit operations against the best reference. Returns None if no reference has words."""
    hypothesis = normalize_hypothesis(hypothesis_text)
    hyp_words = hypothesis.split()
    best = None
    for reference in references:
        ref_words = reference.split()
        if not ref_words:
            continue
        ops = Levenshtein.editops(ref_words, hyp_words)
        counts = Counter(op.tag for op in ops)
        errors = counts['replace'] + counts['delete'] + counts['insert']
        if best is None or errors / len(ref_words) < best['errors'] / best['ref_words']:
            best = {'ref': reference, 'hyp': hypothesis, 'ref_words': len(ref_words), 'hyp_words': len(hyp_words),
                    'S': counts['replace'], 'D': counts['delete'], 'I': counts['insert'], 'errors': errors,
                    'char_errors': Levenshtein.distance(hypothesis, reference), 'ref_chars': len(reference),
                    'ops': [(op.tag, ref_words[op.src_pos] if op.tag != 'insert' else None,
                             hyp_words[op.dest_pos] if op.tag != 'delete' else None) for op in ops]}
    return best


def analyze(name, predictions_path, manifest_path, limit, out_dir):
    rows = {row['id']: row for row in read_jsonl(manifest_path)}
    with open(predictions_path, newline='', encoding='utf-8') as stream:
        predictions = {r['id']: r['raw_hypos'] for r in csv.DictReader(stream)}
    missing = [uid for uid in predictions if uid not in rows]
    if missing:
        raise ValueError(f'{len(missing)} predicted ids are not in the manifest, e.g. {missing[:3]}')

    per_recording = []
    for uid, text in predictions.items():
        row = rows[uid]
        scored = score_recording(text, row['refs'])
        if scored is None:
            continue
        scored.update({'id': uid, 'duration': row['duration'], 'etiology': row['etiology'], 'speaker': row['speaker'],
                       'bucket': duration_bucket(row['duration']), 'capped_errors': min(scored['errors'], scored['ref_words'])})
        per_recording.append(scored)

    def aggregate(items):
        ref_words = sum(r['ref_words'] for r in items)
        ref_chars = sum(r['ref_chars'] for r in items)
        return {'recordings': len(items), 'ref_words': ref_words,
                'wer': sum(r['capped_errors'] for r in items) / max(1, ref_words),
                'diagnostic_wer': sum(r['errors'] for r in items) / max(1, ref_words),
                'cer': sum(min(r['char_errors'], r['ref_chars']) for r in items) / max(1, ref_chars),
                'substitution_rate': sum(r['S'] for r in items) / max(1, ref_words),
                'deletion_rate': sum(r['D'] for r in items) / max(1, ref_words),
                'insertion_rate': sum(r['I'] for r in items) / max(1, ref_words),
                'exact': sum(r['errors'] == 0 for r in items) / max(1, len(items)),
                'empty_outputs': sum(r['hyp_words'] == 0 for r in items)}

    total_errors = sum(r['errors'] for r in per_recording)
    groups = {'overall': aggregate(per_recording)}
    by_bucket = {}
    for _, _, label in DURATION_EDGES:
        items = [r for r in per_recording if r['bucket'] == label]
        if items:
            by_bucket[label] = {**aggregate(items), 'share_of_all_errors': sum(r['errors'] for r in items) / max(1, total_errors),
                                'share_of_recordings': len(items) / len(per_recording)}
    by_etiology = {}
    for etiology in sorted({r['etiology'] for r in per_recording}):
        items = [r for r in per_recording if r['etiology'] == etiology]
        by_etiology[etiology] = {**aggregate(items), 'share_of_all_errors': sum(r['errors'] for r in items) / max(1, total_errors)}
    speakers = defaultdict(list)
    for r in per_recording:
        speakers[r['speaker']].append(r)
    speaker_wers = sorted(((aggregate(items)['wer'], speaker, len(items)) for speaker, items in speakers.items()), reverse=True)

    # Long/short failure modes: runaway (hypothesis much longer than reference) and truncation.
    ratios = [(r['hyp_words'] / r['ref_words'], r) for r in per_recording]
    runaway = sorted([r for ratio, r in ratios if ratio > 1.5 and r['ref_words'] >= 3], key=lambda r: -r['I'])
    truncated = sorted([r for ratio, r in ratios if ratio < 0.5 and r['ref_words'] >= 3], key=lambda r: -r['D'])

    substitutions = Counter((ref, hyp) for r in per_recording for tag, ref, hyp in r['ops'] if tag == 'replace')
    deletions = Counter(ref for r in per_recording for tag, ref, hyp in r['ops'] if tag == 'delete')
    insertions = Counter(hyp for r in per_recording for tag, ref, hyp in r['ops'] if tag == 'insert')
    worst = sorted(per_recording, key=lambda r: -r['errors'])[:25]
    # The worst recordings by raw error count are runaway loops. "Bounded" failures are the ones
    # where the model produced a transcript of plausible length and still got nearly every word
    # wrong: these show what the model cannot recognize, not what its decoder does when it is lost.
    bounded = [r for ratio, r in ratios if 0.5 <= ratio <= 1.5 and r['ref_words'] >= 5]
    worst_bounded = sorted(bounded, key=lambda r: (-min(1.0, r['errors'] / r['ref_words']), -r['errors']))[:25]

    analysis = {
        'name': name, 'predictions': str(predictions_path), 'recordings': len(per_recording), 'groups': groups,
        'by_duration': by_bucket, 'by_etiology': by_etiology,
        'speakers': {'count': len(speakers), 'median_wer': speaker_wers[len(speaker_wers) // 2][0],
                     'worst': [{'speaker': s, 'wer': w, 'recordings': n} for w, s, n in speaker_wers[:10]],
                     'share_of_errors_from_worst_10pct': sum(sum(x['errors'] for x in speakers[s]) for _, s, _ in speaker_wers[:max(1, len(speaker_wers) // 10)]) / max(1, total_errors)},
        'runaway_transcripts': {'count': len(runaway), 'insertions': sum(r['I'] for r in runaway),
                                'share_of_all_errors': sum(r['errors'] for r in runaway) / max(1, total_errors),
                                'examples': [{k: r[k] for k in ('id', 'duration', 'ref', 'hyp')} for r in runaway[:5]]},
        'truncated_transcripts': {'count': len(truncated), 'deletions': sum(r['D'] for r in truncated),
                                  'share_of_all_errors': sum(r['errors'] for r in truncated) / max(1, total_errors),
                                  'examples': [{k: r[k] for k in ('id', 'duration', 'ref', 'hyp')} for r in truncated[:5]]},
        'top_substitutions': [{'ref': a, 'hyp': b, 'count': c} for (a, b), c in substitutions.most_common(30)],
        'top_deletions': [{'word': w, 'count': c} for w, c in deletions.most_common(20)],
        'top_insertions': [{'word': w, 'count': c} for w, c in insertions.most_common(20)],
        'worst_recordings': [{k: r[k] for k in ('id', 'duration', 'etiology', 'ref_words', 'S', 'D', 'I', 'ref', 'hyp')} for r in worst],
        'worst_bounded_recordings': [{k: r[k] for k in ('id', 'duration', 'etiology', 'speaker', 'ref_words', 'S', 'D', 'I', 'ref', 'hyp')}
                                     for r in worst_bounded],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'analysis.json', analysis)
    (out_dir / 'report.md').write_text(render_report(analysis))
    return analysis


def pct(x):
    return f'{100 * x:.1f}%'


def render_report(a):
    o = a['groups']['overall']
    lines = [f'# Error analysis: {a["name"]}', '',
             f'{a["recordings"]} recordings. WER {pct(o["wer"])}, CER {pct(o["cer"])}, diagnostic (uncapped) WER {pct(o["diagnostic_wer"])}. '
             f'Exact transcripts: {pct(o["exact"])}. Empty outputs: {o["empty_outputs"]}.', '',
             f'Error types (share of reference words): substitutions {pct(o["substitution_rate"])}, '
             f'deletions {pct(o["deletion_rate"])}, insertions {pct(o["insertion_rate"])}.', '',
             '## By duration', '', '| bucket | recordings | share of recordings | WER | CER | share of all errors | S / D / I |', '|---|---:|---:|---:|---:|---:|---|']
    for label, g in a['by_duration'].items():
        lines.append(f'| {label} | {g["recordings"]} | {pct(g["share_of_recordings"])} | {pct(g["wer"])} | {pct(g["cer"])} | '
                     f'{pct(g["share_of_all_errors"])} | {pct(g["substitution_rate"])} / {pct(g["deletion_rate"])} / {pct(g["insertion_rate"])} |')
    lines += ['', '## By etiology', '', '| etiology | recordings | WER | CER | share of all errors |', '|---|---:|---:|---:|---:|']
    for label, g in a['by_etiology'].items():
        lines.append(f'| {label} | {g["recordings"]} | {pct(g["wer"])} | {pct(g["cer"])} | {pct(g["share_of_all_errors"])} |')
    s = a['speakers']
    lines += ['', '## Speakers', '', f'{s["count"]} speakers; median speaker WER {pct(s["median_wer"])}; '
              f'the worst 10% of speakers account for {pct(s["share_of_errors_from_worst_10pct"])} of all errors.', '',
              '| worst speakers | WER | recordings |', '|---|---:|---:|']
    lines += [f'| {w["speaker"][:8]}… | {pct(w["wer"])} | {w["recordings"]} |' for w in s['worst'][:5]]
    r, t = a['runaway_transcripts'], a['truncated_transcripts']
    lines += ['', '## Length failures', '',
              f'Runaway transcripts (hypothesis > 1.5x reference length): {r["count"]}, {r["insertions"]} insertions, {pct(r["share_of_all_errors"])} of all errors.',
              f'Truncated transcripts (hypothesis < 0.5x reference length): {t["count"]}, {t["deletions"]} deletions, {pct(t["share_of_all_errors"])} of all errors.', '']
    for title, examples in (('Runaway examples', r['examples']), ('Truncated examples', t['examples'])):
        if examples:
            lines += [f'### {title}', '']
            for e in examples:
                lines += [f'- {e["duration"]:.1f} s `{e["id"][:8]}…`', f'  - ref: {e["ref"][:160]}', f'  - hyp: {e["hyp"][:160]}']
            lines.append('')
    lines += ['## Most frequent errors', '', '| substitution (ref → hyp) | count |', '|---|---:|']
    lines += [f'| {x["ref"]} → {x["hyp"]} | {x["count"]} |' for x in a['top_substitutions'][:15]]
    lines += ['', '| deleted word | count | | inserted word | count |', '|---|---:|---|---|---:|']
    for d, i in zip(a['top_deletions'][:10], a['top_insertions'][:10]):
        lines.append(f'| {d["word"]} | {d["count"]} | | {i["word"]} | {i["count"]} |')
    lines += ['', '## Worst recordings (most errors; mostly runaway decoding)', '']
    for w in a['worst_recordings'][:10]:
        lines += [f'- {w["duration"]:.1f} s, {w["etiology"]}, {w["ref_words"]} ref words, S/D/I {w["S"]}/{w["D"]}/{w["I"]}',
                  f'  - ref: {w["ref"][:200]}', f'  - hyp: {w["hyp"][:200]}']
    lines += ['', '## Worst bounded recordings (plausible length, nearly every word wrong)', '']
    for w in a.get('worst_bounded_recordings', [])[:10]:
        wer = (w['S'] + w['D'] + w['I']) / w['ref_words']
        lines += [f'- {w["duration"]:.1f} s, {w["etiology"]}, speaker `{w["speaker"][:8]}…`, {w["ref_words"]} ref words, WER {pct(wer)}',
                  f'  - ref: {w["ref"][:200]}', f'  - hyp: {w["hyp"][:200]}']
    return '\n'.join(lines) + '\n'


def render_comparison(analyses):
    names = [a['name'] for a in analyses]
    lines = ['# Model comparison', '', '| model | recordings | WER | CER | exact | empty | S / D / I |', '|---|---:|---:|---:|---:|---:|---|']
    for a in analyses:
        o = a['groups']['overall']
        lines.append(f'| {a["name"]} | {a["recordings"]} | {pct(o["wer"])} | {pct(o["cer"])} | {pct(o["exact"])} | {o["empty_outputs"]} | '
                     f'{pct(o["substitution_rate"])} / {pct(o["deletion_rate"])} / {pct(o["insertion_rate"])} |')
    lines += ['', '## Failure modes', '',
              '| model | runaway transcripts | share of errors from runaways | truncated transcripts | worst-10% speakers\' share of errors | median speaker WER |',
              '|---|---:|---:|---:|---:|---:|']
    for a in analyses:
        r, t, s = a['runaway_transcripts'], a['truncated_transcripts'], a['speakers']
        lines.append(f"| {a['name']} | {r['count']} | {pct(r['share_of_all_errors'])} | {t['count']} | "
                     f"{pct(s['share_of_errors_from_worst_10pct'])} | {pct(s['median_wer'])} |")
    lines += ['', '## WER by duration', '', '| bucket | ' + ' | '.join(names) + ' |', '|---|' + '---:|' * len(names)]
    for _, _, label in DURATION_EDGES:
        cells = [pct(a['by_duration'][label]['wer']) if label in a['by_duration'] else '–' for a in analyses]
        if any(c != '–' for c in cells):
            lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## WER by etiology', '', '| etiology | ' + ' | '.join(names) + ' |', '|---|' + '---:|' * len(names)]
    for label in sorted({e for a in analyses for e in a['by_etiology']}):
        lines.append(f'| {label} | ' + ' | '.join(pct(a['by_etiology'][label]['wer']) if label in a['by_etiology'] else '–' for a in analyses) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predictions', type=Path, action='append', required=True)
    parser.add_argument('--name', action='append', required=True)
    parser.add_argument('--manifest', type=Path, default=Path('manifests/dev.jsonl'))
    parser.add_argument('--out', type=Path, default=Path('runs/analysis'))
    args = parser.parse_args()
    if len(args.predictions) != len(args.name):
        raise ValueError('Give one --name per --predictions')
    analyses = []
    for predictions, name in zip(args.predictions, args.name):
        analysis = analyze(name, resolve(predictions), resolve(args.manifest), None, resolve(args.out) / name)
        analyses.append(analysis)
        o = analysis['groups']['overall']
        print(f'{name}: {analysis["recordings"]} recordings, WER {pct(o["wer"])}, CER {pct(o["cer"])} -> {resolve(args.out) / name / "report.md"}')
    if len(analyses) > 1:
        (resolve(args.out) / 'comparison.md').write_text(render_comparison(analyses))
        print(f'comparison -> {resolve(args.out) / "comparison.md"}')


if __name__ == '__main__':
    main()

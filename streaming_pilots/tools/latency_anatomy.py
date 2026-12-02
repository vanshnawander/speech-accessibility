"""Where does the first-stable-token latency (TTFT-stable) come from? Decomposes every utterance of a
Track 2 latency run (official harness, partial_results.json) into:

  speak      MFA speech start -> end of the first word (the speaker is still talking; irreducible
             for a word-level metric unless the model guesses the word before it ends)
  chunk      end of the first word -> the moment the encoder chunk that contains it is complete
             (chunk size + lookahead, rounded up to the harness's 100 ms audio pieces)
  emit       that chunk -> the chunk at which the stable first word first appears
             (extra encoder chunks the transducer waits for before emitting the word)
  compute    audio available for that step -> callback time (CPU time of the step(s) and queueing)

Chunk schedule of submission/nemo_track2/model.py: step k needs `need_k` complete feature frames
(10 ms hop, 25 ms window centred on a 512-sample FFT, so frame t needs samples up to t*160+256);
first step chunk[0] frames, later steps chunk[1] frames each. The harness sends 100 ms pieces in
real time: piece i (audio up to (i+1)*0.1 s) is sent at i*0.1 s, so step k can run at
(ceil(samples_k / 1600) - 1) * 0.1 s.

Usage: python tools/latency_anatomy.py RUN_DIR CHUNK0 CHUNK1 OUT_JSON
"""
import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

TG = Path.home() / 'Documents/speech-accessibility/external_data/sapc_dataroot/manifest/tmp/mfa_aligned/Dev_cand_textgrid'
MAN = Path.home() / 'Documents/speech-accessibility/external_data/sapc_dataroot/manifest/Dev_streaming.csv'


def words(tg_path):
    t = tg_path.read_text(errors='replace')
    tier = t.split('name = "words"', 1)[1].split('item [2]', 1)[0]
    out = []
    for xmin, xmax, text in re.findall(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*?)"', tier):
        if text.strip():
            out.append((float(xmin), float(xmax), text.strip().lower()))
    return out


def step_audio_time(k, c0, c1):
    frames = c0 + k * c1
    samples = (frames - 1) * 160 + 256
    # The harness sends piece i (audio up to (i+1)*0.1 s) at time i*0.1 s after the first send.
    return (math.ceil(samples / 1600) - 1) * 0.1


def stable_index(events):
    final = events[-1]['text'].split()
    target = final[0] if final else ''
    idx = len(events) - 1
    for i in range(len(events) - 2, -1, -1):
        w = events[i]['text'].split()
        if (w[0] if w else '') == target:
            idx = i
        else:
            break
    return idx


def main():
    run, c0, c1, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    data = json.loads((run / 'Dev_streaming.partial_results.json').read_text())
    man = {r['id']: r for r in csv.DictReader(MAN.open())}
    rows = []
    for uid, rec in data.items():
        m = man.get(uid)
        tg = TG / m['speaker'] / f'{uid}.TextGrid' if m else None
        if not m or not tg.exists():
            continue
        ev = [e for e in rec['events'] if e.get('event') == 'partial_callback']
        allev = rec['events']
        t0 = rec['timing']['audio_send_start_time']
        speech = float(m['mfa_speech_start'])
        w = words(tg)
        si = stable_index(allev)
        t_stable = allev[si]['time'] - t0
        final_first = (allev[-1]['text'].split() or [''])[0]
        w1 = w[0] if w else (speech, speech, '')
        # Steps are 1:1 with partial callbacks; the stable event may be the final one (after input_finished).
        is_final = si >= len(ev)
        k_star = min(si, len(ev) - 1)
        k_min = 0
        while step_audio_time(k_min, c0, c1) < w1[1] and k_min < 10_000:
            k_min += 1
        b_min = step_audio_time(k_min, c0, c1)
        b_star = step_audio_time(k_star, c0, c1) if not is_final else float(m['duration'])
        b_star = max(b_star, b_min)
        rows.append({
            'id': uid, 'etiology': m['etiology'], 'duration': float(m['duration']), 'speech_start': speech,
            'w1': w1[2], 'w1_start': w1[0], 'w1_end': w1[1], 'final_first_word': final_first,
            'first_word_match': final_first == re.sub(r"[^a-z']", '', w1[2]),
            'ttft_stable': t_stable - speech, 'speak': w1[1] - speech, 'chunk': b_min - w1[1],
            'emit': b_star - b_min, 'compute': t_stable - b_star, 'stable_at_final': is_final,
            'steps_after_word': k_star - k_min if not is_final else None,
        })
    keys = ('ttft_stable', 'speak', 'chunk', 'emit', 'compute')
    summ = {k: {'median': round(st.median(r[k] for r in rows), 3), 'mean': round(st.mean(r[k] for r in rows), 3)} for k in keys}
    by = {}
    for r in rows:
        by.setdefault(r['etiology'], []).append(r)
    summ_eti = {e: {k: round(st.median(r[k] for r in rs), 3) for k in keys} | {'n': len(rs)} for e, rs in by.items()}
    res = {'run': run.name, 'chunk_frames': [c0, c1], 'n': len(rows), 'summary': summ, 'by_etiology': summ_eti,
           'stable_only_at_final': sum(r['stable_at_final'] for r in rows),
           'first_word_correct': sum(r['first_word_match'] for r in rows), 'rows': rows}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    main()

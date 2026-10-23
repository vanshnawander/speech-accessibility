"""Summarize already-scored errors; never train on Dev transcripts."""
from pathlib import Path
from collections import Counter
import gzip,json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/cohere_error_analysis_20261021'
rows=[json.loads(line) for line in gzip.open(OUT/'per_record_errors.jsonl.gz','rt')]
d=json.loads((OUT/'summary.json').read_text());speakers=json.loads((OUT/'speaker_and_error_type_summary.json').read_text())
for result,items in [(d['full_dev_reproduced'],rows)]+[(r,[x for x in rows if x['bucket']==r['bucket']]) for r in d['length_bucket_metrics']]:
 result['normalized_empty_hypotheses']=result.pop('empty_outputs',result.get('normalized_empty_hypotheses',0))
 result['raw_empty_outputs']=sum(not r['hypothesis'].strip() for r in items)
out_original=OUT/'summary_before_empty_label_clarification.json'
if not out_original.exists():out_original.write_text((OUT/'summary.json').read_text())
(OUT/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
unknown=[r for r in rows if '<unk>' in r['hypothesis'].lower()]
unknown_only=[r for r in unknown if not r['hypothesis'].lower().replace('<unk>','').strip()]
confusions=Counter()
from rapidfuzz.distance import Levenshtein
for r in rows:
 ref=r['reference'].split();hyp=r['normalized_hypothesis'].split()
 for op in Levenshtein.editops(ref,hyp):
  if op.tag=='replace':confusions[(ref[op.src_pos],hyp[op.dest_pos])]+=1
summary={'unknown_token_outputs':len(unknown),'unknown_only_outputs':len(unknown_only),
 'normalized_exact_word_transcripts':sum(r['wer']==0 for r in rows),
 'speaker_top10_word_error_share':speakers['top_10_speakers_fraction_of_word_errors'],
 'speaker_top10_recording_share':sum(r['records'] for r in speakers['speaker_metrics'][:10])/47929,
 'common_substitutions':[dict(reference=k[0],hypothesis=k[1],count=n) for k,n in confusions.most_common(40)]}
(OUT/'failure_patterns.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

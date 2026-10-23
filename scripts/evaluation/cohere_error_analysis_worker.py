"""Official-SGML-derived micro WER/CER, duration distributions and failure cases."""
from pathlib import Path
from collections import Counter,defaultdict
import ast
import csv
import gzip
import hashlib
import json
import math
import re
import typing
import numpy as np
from rapidfuzz.distance import Levenshtein

OUT=Path('/runs/experiments/asr_second_order_20261021_v1/analysis')
PARENT=Path('/runs/experiments/cohere_lora_20261014_v1/evaluations/epoch_03_full/full')
EDGES=[0,1,2,3,5,8,12,20,35,60,120,float('inf')]
LABELS=['0–1','1–2','2–3','3–5','5–8','8–12','12–20','20–35','35–60','60–120','120+']


def bucket(seconds):return next(i for i,(lo,hi) in enumerate(zip(EDGES,EDGES[1:])) if lo<seconds<=hi)

def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def official_parser(path):
    # Execute the exact competition parser function, without importing its GPU/torch stack.
    module=ast.parse(Path('/app/compute_metrics_source.py').read_text())
    function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='parse_sgml_csdi')
    scope={'re':re,'List':typing.List}
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<official SGML parser>','exec'),scope)
    predictions,references=scope['parse_sgml_csdi'](str(path),process_unk=True,unk_token='unk')
    ids=[int(x) for x in re.findall(r'<PATH\s+id="\(utt(\d+)\)"',path.read_text())]
    if len(ids)!=len(predictions) or len(set(ids))!=len(ids):raise RuntimeError('SGML identity mismatch')
    return {i:(p,r) for i,p,r in zip(ids,predictions,references)}


def selected_counts(p1,p2,r1,r2,chars=False):
    pairs=[(p1,r1),(p2,r2)];values=[]
    for p,r in pairs:
        a,b=(p,r) if chars else (p.split(),r.split())
        n=len(b);ed=Levenshtein.distance(a,b);clipped=min(ed,n) if n else ed
        values.append((clipped/n if n else float('inf'),float(clipped),float(n)))
    a,b=values
    if a[0]<b[0]:return a[1],a[2],0
    if b[0]<a[0]:return b[1],b[2],1
    return .5*(a[1]+b[1]),.5*(a[2]+b[2]),0


def run(commit):
    OUT.mkdir(parents=True,exist_ok=True)
    datasets={}
    distribution={}
    for split,count in [('Train',336075),('Dev',47929)]:
        with Path(f'/source/SAPC2-train-dev/manifest/{split}.csv').open() as f:rows=list(csv.DictReader(f))
        if len(rows)!=count or len({r['id'] for r in rows})!=count:raise RuntimeError('Manifest coverage differs')
        datasets[split]=rows;durations=np.array([float(r['duration']) for r in rows])
        distribution[split]={'records':count,'speakers':len({r['speaker'] for r in rows}),'audio_hours':float(durations.sum()/3600),
           'min_seconds':float(durations.min()),'max_seconds':float(durations.max()),
           'percentiles':{str(q):float(np.percentile(durations,q)) for q in [25,50,75,90,95,99]},
           'buckets':[{'bucket':label,'records':sum(bucket(x)==i for x in durations),
              'audio_hours':float(sum(x for x in durations if bucket(x)==i)/3600)} for i,label in enumerate(LABELS)]}
    with gzip.open(OUT/'all_train_dev_audio_lengths.csv.gz','wt',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['split','id','speaker','duration_seconds','bucket'])
        for split,rows in datasets.items():
            writer.writerows((split,r['id'],r['speaker'],r['duration'],LABELS[bucket(float(r['duration']))]) for r in rows)
    sgml=PARENT/'sclite/sctk'
    first=official_parser(sgml/'Dev-full.ref1.sgml');second=official_parser(sgml/'Dev-full.ref2.sgml')
    if set(first)!=set(range(1,47930)) or set(first)!=set(second):raise RuntimeError('Need every official Dev alignment')
    raw={json.loads(line)['id']:json.loads(line) for line in (PARENT/'segments.jsonl').open()}
    records=[];groups=defaultdict(list)
    for index,row in enumerate(datasets['Dev'],1):
        p1,r1=first[index];p2,r2=second[index]
        we,wn,choice=selected_counts(p1,p2,r1,r2);ce,cn,_=selected_counts(p1,p2,r1,r2,True)
        ref=(r1,r2)[choice];hyp=(p1,p2)[choice]
        operations=Counter(op.tag for op in Levenshtein.editops(ref.split(),hyp.split()))
        words=hyp.split();ngrams=[tuple(words[i:i+3]) for i in range(max(0,len(words)-2))]
        maximum_repeat=max(Counter(ngrams).values(),default=0)
        types=[]
        if not hyp:types.append('empty')
        if maximum_repeat>=3:types.append('repetition')
        if operations['delete']>=max(2,len(ref.split())*.5):types.append('deletion_heavy')
        if operations['insert']>=max(2,len(ref.split())*.5):types.append('insertion_heavy')
        if operations['replace']:types.append('substitution')
        d={'id':row['id'],'speaker':row['speaker'],'duration_seconds':float(row['duration']),
           'bucket':LABELS[bucket(float(row['duration']))],'word_errors':we,'reference_words':wn,'char_errors':ce,'reference_chars':cn,
           'wer':we/wn if wn else None,'cer':ce/cn if cn else None,'reference':ref,'hypothesis':raw[row['id']]['text'],
           'normalized_hypothesis':hyp,'word_operations_unclipped':dict(operations),'error_types':types,
           'generation_capped':bool(raw[row['id']].get('generation_capped',False)),
           'note':'Reference selection ties average counts for metrics; displayed reference is the first tied reference.'}
        records.append(d);groups[d['bucket']].append(d)
    def aggregate(items):
        a=[sum(x[key] for x in items) for key in ['word_errors','reference_words','char_errors','reference_chars']]
        return {'records':len(items),'wer':a[0]/a[1] if a[1] else None,'cer':a[2]/a[3] if a[3] else None,
                'word_errors':a[0],'reference_words':a[1],'char_errors':a[2],'reference_chars':a[3],
                'empty_outputs':sum('empty' in x['error_types'] for x in items),
                'generation_capped':sum(x['generation_capped'] for x in items)}
    full=aggregate(records);expected=json.loads((PARENT/'results.json').read_text())
    for metric in ('wer','cer'):
        if abs(full[metric]-expected[metric])>2e-7:raise RuntimeError(f'Official full-score reproduction failed: {metric}: {full[metric]} != {expected[metric]}')
    metrics=[];rng=np.random.default_rng(20261021)
    speakers=sorted({r['speaker'] for r in records})
    resamples=rng.integers(0,len(speakers),(500,len(speakers)))
    for label in LABELS:
        values=groups[label];m={'bucket':label,**aggregate(values)}
        if values:
            per=np.array([[sum(x[key] for x in values if x['speaker']==s) for key in ['word_errors','reference_words','char_errors','reference_chars']] for s in speakers])
            totals=per[resamples].sum(axis=1)
            for name,e,n in [('wer',0,1),('cer',2,3)]:
                ratios=totals[totals[:,n]>0,e]/totals[totals[:,n]>0,n]
                m[name+'_speaker_bootstrap_95ci']=[float(x) for x in np.percentile(ratios,[2.5,97.5])]
        m['fraction_of_dev_word_errors']=m['word_errors']/full['word_errors'] if full['word_errors'] else 0
        m['matching_train_records']=distribution['Train']['buckets'][LABELS.index(label)]['records']
        metrics.append(m)
    with (OUT/'per_record_errors.jsonl').open('w') as f:
        for item in records:f.write(json.dumps(item,allow_nan=False)+'\n')
    selected={label:sorted([r for r in groups[label] if r['wer'] and r['reference_words']>=5],key=lambda r:(-r['word_errors'],-r['cer']))[:10] for label in LABELS}
    write(OUT/'failure_examples_by_bucket.json',selected)
    summary={'model':'Cohere epoch-3 LoRA, immutable prior full-Dev evaluation','source':str(PARENT),'scoring':'Exact competition SGML UNK handling, clipped min-two-reference counts including tie averaging',
       'full_dev_reproduced':full,'original_full_dev':{'wer':expected['wer'],'cer':expected['cer']},'duration_distribution':distribution,
       'length_bucket_metrics':metrics,'confidence_intervals':'500 speaker-cluster bootstrap resamples; descriptive development uncertainty',
       'training_focus_candidates':[{'bucket':m['bucket'],'dev_wer':m['wer'],'dev_cer':m['cer'],'fraction_of_dev_word_errors':m['fraction_of_dev_word_errors'],'matching_train_records':m['matching_train_records']} for m in sorted(metrics,key=lambda m:-m['fraction_of_dev_word_errors'])],
       'training_policy':'Use matching Train IDs for diagnostics or weighting. Dev audio/transcripts are never copied to Train.'}
    write(OUT/'summary.json',summary);commit();return summary

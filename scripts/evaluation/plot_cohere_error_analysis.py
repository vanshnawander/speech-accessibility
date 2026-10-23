"""Render complete-data duration distributions and verified official bucket metrics."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cohere_error_analysis_20261021'
d=json.loads((OUT/'summary.json').read_text());rows=d['length_bucket_metrics'];x=np.arange(len(rows));labels=[r['bucket'] for r in rows]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.bbox':'tight'})


def save(fig,name):
    for extension in ('png','pdf'):fig.savefig(OUT/f'{name}.{extension}')
    plt.close(fig)


fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained')
for split,color,offset in [('Train','#2166ac',-.2),('Dev','#d95f02',.2)]:
    data=d['duration_distribution'][split]
    counts=np.array([b['records'] for b in data['buckets']]);hours=np.array([b['audio_hours'] for b in data['buckets']])
    axes[0].bar(x+offset,counts/data['records']*100,width=.38,label=f"{split}: {data['records']:,} recordings",color=color)
    axes[1].bar(x+offset,hours/hours.sum()*100,width=.38,label=f"{split}: {data['audio_hours']:.2f} hours",color=color)
axes[0].set(ylabel='Recordings in each bucket (%)',title='Complete Train and Dev audio-length distributions — no duration filtering')
axes[1].set(ylabel='Audio hours in each bucket (%)',xlabel='Recording duration (seconds)')
for ax in axes:
    ax.set_xticks(x,labels);ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
save(fig,'train_dev_duration_distributions')

fig,axes=plt.subplots(2,1,figsize=(13,9),layout='constrained')
for metric,color,marker in [('wer','#2166ac','o'),('cer','#b2182b','s')]:
    points=np.array([r[metric]*100 if r[metric] is not None else np.nan for r in rows])
    ci=np.array([r.get(metric+'_speaker_bootstrap_95ci',[np.nan,np.nan]) for r in rows])*100
    axes[0].plot(x,points,marker=marker,color=color,label=metric.upper(),linewidth=2)
    axes[0].fill_between(x,ci[:,0],ci[:,1],color=color,alpha=.1)
    for index,value in enumerate(points):
        if np.isfinite(value):axes[0].annotate(f'{value:.1f}',(index,value),xytext=(0,7 if metric=='wer' else -14),textcoords='offset points',ha='center',fontsize=8,color=color)
axes[0].set(ylabel='Official error rate (%)',title='Cohere epoch-3 LoRA: all 47,929 Dev recordings\nFull Dev: WER 8.4033%, CER 5.5940%; bands show speaker-bootstrap 95% intervals')
axes[0].legend();axes[0].set_ylim(bottom=0)
record_share=np.array([r['records'] for r in rows])/47929*100
error_share=np.array([r['fraction_of_dev_word_errors'] for r in rows])*100
axes[1].bar(x-.2,record_share,.38,color='#777777',label='Share of Dev recordings')
axes[1].bar(x+.2,error_share,.38,color='#b2182b',label='Share of all word errors')
axes[1].set(ylabel='Share (%)',xlabel='Recording duration in seconds; sample counts are shown below each bucket')
axes[1].legend()
for ax in axes:
    ax.set_xticks(x,[f"{r['bucket']}\nn={r['records']:,}" for r in rows]);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
save(fig,'cohere_wer_cer_by_duration')

with (OUT/'duration_bucket_metrics.csv').open('w',newline='') as stream:
    fields=['bucket','records','matching_train_records','wer','cer','word_errors','reference_words','char_errors','reference_chars','fraction_of_dev_word_errors','normalized_empty_hypotheses','raw_empty_outputs','generation_capped']
    writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)

lines=['# Cohere error analysis: entire Dev and complete duration census','',
       'The immutable epoch-3 LoRA evaluation was rescored from its retained SCTK alignments. All 47,929 IDs are covered. The recomputed 8.4033% WER / 5.5940% CER matches the original full-Dev report.','',
       '![Complete duration distributions](train_dev_duration_distributions.png)','',
       '![Cohere metrics by duration](cohere_wer_cer_by_duration.png)','',
       '| Audio seconds | Dev recordings | Matching Train recordings | WER | CER | Share of word errors |',
       '| --- | ---: | ---: | ---: | ---: | ---: |']
for row in rows:
    wer=f"{row['wer']*100:.2f}%" if row['wer'] is not None else '—';cer=f"{row['cer']*100:.2f}%" if row['cer'] is not None else '—'
    lines.append(f"| {row['bucket']} | {row['records']:,} | {row['matching_train_records']:,} | {wer} | {cer} | {row['fraction_of_dev_word_errors']*100:.2f}% |")
lines+=['','The 1–2-second bucket has the highest error rate, but only 0.57% of all word errors. The 12–35-second buckets contribute 34.51% of word errors, making them a larger source of correctable errors. Both deserve Train-side diagnosis. The 0–1-second Dev bucket is empty; no accuracy is asserted there.','',
        'All 336,075 Train and 47,929 Dev durations are preserved in `all_train_dev_audio_lengths.csv.gz`. The figures use every recording. Error rates are ratios of summed reference-weighted counts, with official clipped min-two-reference and tie handling; they are not averages of per-record percentages.','',
        'Use the matching Train cohorts for any further diagnostics or weighting. Do not add the Dev examples or their transcripts to training.']
examples=OUT/'failure_examples_by_bucket.json'
if examples.exists():
    data=json.loads(examples.read_text())
    lines+=['','## Specific failure examples','', 'Examples below are ranked by total word errors within each bucket; this highlights substantive errors rather than ranking a one-word clip solely by percentage. These examples describe the prior epoch-3 model, not an unscored new training checkpoint.']
    for bucket in ['1–2','12–20','20–35','35–60','120+']:
        lines+=['',f'### {bucket} seconds','']
        for sample in data.get(bucket,[])[:3]:
            lines+=[f"**{sample['id']}** — {sample['duration_seconds']:.2f}s, WER {sample['wer']*100:.1f}%, CER {sample['cer']*100:.1f}%; {', '.join(sample['error_types']) or 'mixed edits'}.",
                    '',f"Reference: {sample['reference']}",'',f"Prediction: {sample['hypothesis']}",'']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(OUT/'REPORT.md')

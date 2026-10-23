"""Plot approved eight-bucket count balance from the complete Train duration census."""
import csv,gzip,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from asr_balanced_rl import bucket,LABELS
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'artifacts/asr_balanced_fast_rl_20261021';out.mkdir(parents=True,exist_ok=True)
counts=[0]*8;hours=[0.]*8
with gzip.open(ROOT/'artifacts/cohere_error_analysis_20261021/all_train_dev_audio_lengths.csv.gz','rt') as stream:
    for row in csv.DictReader(stream):
        if row['split']!='Train':continue
        b=bucket(float(row['duration_seconds']));counts[b]+=1;hours[b]+=float(row['duration_seconds'])/3600
maximum=max(counts)
records=[{'bucket':label,'unique_recordings':n,'original_hours':h,'balanced_draws':maximum,
          'balanced_share':.125,'mean_repeat_factor':maximum/n,'expected_draw_hours':h*maximum/n}
         for label,n,h in zip(LABELS,counts,hours)]
assert sum(counts)==336075 and maximum*8==829280
(out/'balanced_sampling_plan.json').write_text(json.dumps({'unique_train':sum(counts),'draws_per_balanced_epoch':maximum*8,
    'audio_hours_note':'Expected drawn hours; exact hours depend on the seeded remainder draws in each worker.',
    'approved_merged_tails':True,'buckets':records},indent=2)+'\n')
with (out/'balanced_sampling_plan.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
fig,axes=plt.subplots(1,2,figsize=(13,5.1),layout='constrained')
x=list(range(8));axes[0].bar(x,counts,color='#4678a8');axes[1].bar(x,[maximum]*8,color='#359879')
for ax,title,values in zip(axes,('Original Train: 336,075 unique recordings','Balanced epoch: 829,280 draws; all originals retained'),(counts,[maximum]*8)):
    ax.set_title(title,fontsize=11);ax.set_xticks(x,LABELS,rotation=35,ha='right');ax.set_xlabel('Audio length (seconds)');ax.set_ylabel('Record draws');ax.set_ylim(0,125000);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    for i,n in enumerate(values):ax.text(i,n+2200,f'{n:,}',ha='center',va='bottom',fontsize=8)
fig.suptitle('Approved equal duration-bucket sampling',fontsize=15)
fig.savefig(out/'balanced_sampling_distribution.png',dpi=180);fig.savefig(out/'balanced_sampling_distribution.pdf');plt.close(fig)
print(json.dumps({'draws_per_epoch':maximum*8,'original_hours':sum(hours),'expected_draw_hours':sum(r['expected_draw_hours'] for r in records),'buckets':records},indent=2))

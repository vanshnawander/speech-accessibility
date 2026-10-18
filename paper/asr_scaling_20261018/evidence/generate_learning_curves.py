"""Plot audited within-family development trajectories, not a scaling law."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ledger = json.loads((ROOT / 'evidence/experiment_ledger.json').read_text())
rows = {r['id']: r for r in ledger['experiments']}
families = [
    ('Cohere Transcribe (2.066B)', ['cohere_base_matched'] +
     ['cohere_lora_epoch' + str(i) for i in range(1, 6)], 3),
    ('Moonshine Tiny (27.09M)', ['tiny_gpu_epoch' + str(i) for i in range(6)], 5),
]
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, axes = plt.subplots(1, 2, figsize=(7, 2.75), sharey=True)
for ax, (title, ids, best) in zip(axes, families):
    for metric, color, style in [('wer_percent', '#2166ac', '-'),
                                 ('cer_percent', '#b35806', '--')]:
        values = [rows[key][metric] for key in ids]
        ax.plot(range(6), values, style, marker='o', markersize=4,
                color=color, label=metric[:3].upper())
        ax.scatter(best, values[best], s=75, marker='o', facecolors='none',
                   edgecolors=color, linewidths=1.2, zorder=4)
    ax.set_title(title)
    ax.set_xlabel('Adaptation epoch (0 = pretrained baseline)')
    ax.set_xticks(range(6))
    ax.set_ylim(0, 43)
    ax.grid(axis='y', alpha=.22)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('Full-Dev error (%)')
axes[1].legend(frameon=False, loc='upper right')
fig.tight_layout()
out = ROOT / 'figures'; out.mkdir(exist_ok=True)
fig.savefig(out / 'full_dev_learning_curves.pdf', bbox_inches='tight')
fig.savefig(out / 'full_dev_learning_curves.png', dpi=190, bbox_inches='tight')
(out / 'full_dev_learning_curves.sources.json').write_text(json.dumps({
    'source': 'evidence/experiment_ledger.json',
    'experiment_ids': [key for _, ids, _ in families for key in ids],
    'scope': 'Single-seed within-family GPU full-Dev trajectories; separate evaluation protocols; circles mark selected epochs; Cohere curve uses unmerged adapters.'
}, indent=2) + '\n')
print(out / 'full_dev_learning_curves.pdf')

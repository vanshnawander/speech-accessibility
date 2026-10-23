"""Summarize the completed local sweep, including clearly separate edit diagnostics."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cohere_decoding_local_20261020'
sys.path.insert(0,str(ROOT/'SAPC-template/utils'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--epochs',nargs='+',type=int,default=[3,5]);args=parser.parse_args()
    from compute_metrics import parse_sgml_csdi
    from rapidfuzz.distance import Levenshtein
    sample=json.loads((OUT/'sample_report.json').read_text())
    summaries=[]
    for epoch in args.epochs:
        directory=OUT/f'epoch_{epoch:02d}'
        report=json.loads((directory/'comparison.json').read_text())
        journal=[json.loads(line) for line in (directory/'predictions.jsonl').read_text().splitlines()]
        assert len(journal)==1000
        greedy={r['id']:r['conditions']['greedy']['raw_hypos'] for r in journal}
        for condition in report['conditions']:
            name=condition['name']
            hypotheses,references=parse_sgml_csdi(directory/f'scores/{name}/sclite/sctk/sample.ref1.sgml')
            totals={'substitutions':0,'deletions':0,'insertions':0,'reference_words':0}
            for hyp,ref in zip(hypotheses,references):
                words=ref.split();totals['reference_words']+=len(words)
                for op in Levenshtein.editops(words,hyp.split()):
                    totals[{'replace':'substitutions','delete':'deletions','insert':'insertions'}[op.tag]]+=1
            diagnostic={**totals,'scope':'Unclipped single-reference word edits against SCTK/UNK-reconstructed disfluency-preserving ref1; not the official clipped min-two-reference headline score',
                'wer':sum(totals[k] for k in ('substitutions','deletions','insertions'))/max(1,totals['reference_words'])}
            condition['edit_diagnostic_ref1']=diagnostic
            condition['changed_from_greedy_records']=sum(r['conditions'][name]['raw_hypos']!=greedy[r['id']] for r in journal)
            summaries.append(condition)
        selected_name=report['selected']['name']
        report['selected']=next(x for x in report['conditions'] if x['name']==selected_name)
        (directory/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    result={'state':'decoding_comparison_complete','epochs':args.epochs,'sample':sample,'conditions':summaries,
        'selected':{str(e):json.loads((OUT/f'epoch_{e:02d}/comparison.json').read_text())['selected'] for e in args.epochs},
        'scope':'Matched local Dev1000 comparison, selected on this same subset; not full Dev or Test',
        'timing':'Per-record audio/preprocessing plus shared encoder charged once per condition and its decoder; excludes startup; not streaming TTFT'}
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=['epoch','condition','num_beams','length_penalty','WER_percent','CER_percent','inference_seconds','compute_rtf','peak_allocated_gb','empty_outputs','generation_capped','ref1_substitutions','ref1_deletions','ref1_insertions','changed_from_greedy_records']
    with (OUT/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in summaries:
            w.writerow({'epoch':r['epoch'],'condition':r['name'],'num_beams':r['num_beams'],'length_penalty':r['length_penalty'],
                'WER_percent':100*r['metrics']['wer'],'CER_percent':100*r['metrics']['cer'],
                **{k:r[k] for k in ('inference_seconds','compute_rtf','peak_allocated_gb','empty_outputs','generation_capped','changed_from_greedy_records')},
                **{'ref1_'+k:r['edit_diagnostic_ref1'][k] for k in ('substitutions','deletions','insertions')}})
    lines=['# Local Cohere decoding comparison: epochs 3 and 5','',f'All {len(summaries)} conditions use the same 1,000 official Dev recordings (123 speakers, 2.3295 hours).',
        'These are development subset results selected on that same subset, not full-Dev or challenge Test scores.','',
        '| Epoch | Decoding | Length penalty | WER (%) | CER (%) | Estimated standalone inference (s) | Peak allocated GPU (GB) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['epoch']} | {'Greedy' if r['num_beams']==1 else 'Beam '+str(r['num_beams'])} | {r['length_penalty']:.1f} | {100*r['metrics']['wer']:.4f} | {100*r['metrics']['cer']:.4f} | {r['inference_seconds']:.1f} | {r['peak_allocated_gb']:.3f} |")
    lines+=['','The encoder was computed once per native chunk and reused across decoding settings. Timings charge that encoder and preprocessing to every condition, plus its own decoder. They exclude initialization and the other six decoder runs. They are offline computation measurements, not streaming TTFT.','',
        'The first three epoch-3 records were completed in the integration pilot, then resumed without changing any generation settings or record IDs. Every recording has a durable all-condition journal entry; all audio hashes are checked before official scoring.','',
        'Single-reference substitution/deletion/insertion diagnostics are in comparison.csv and comparison.json. They are deliberately separate from official clipped dual-reference WER/CER.','',
        'Models: BF16, no quantization, native Transformers 5.16.1 / Torch 2.9.1+cu128 on local RTX 4050 Laptop GPU. Beam widths 1/2/4 and length penalties 0.8/1.0/1.2 are an inference sweep; no retraining or cloud GPU was used.','',
        'Run/resume:','```bash','PYTHONPATH=training_deps:local_eval_deps TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \\',
        '  /home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/evaluation/run_cohere_beam_local.py','```','',
        'Both epochs will be packaged separately with the selected decoding settings. The existing epoch-3 full-Dev greedy score and epoch-5 unmerged full-Dev score are historical comparators; neither is reassigned to a newly selected beam package.','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps(result['selected'],indent=2))


if __name__=='__main__':main()

"""Check the revised paper against its frozen metric ledger and source hashes."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'workshop-draft'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def rows(name):
    return [line for line in (PAPER/'tables'/name).read_text().splitlines()
            if '&' in line and line.rstrip().endswith('\\\\') and not line.startswith('\\toprule')]


def main():
    checks=json.loads((PAPER/'evidence/editorial_checks_20261020.json').read_text())
    sources=[]
    for record in checks['results']:
        path=ROOT/record['source']
        actual=sha(path)
        assert actual==record['sha256'],record['source']
        sources.append({'source':record['source'],'sha256':actual,'matches':True})
    ledger=json.loads((PAPER/'evidence/experiment_ledger.json').read_text())
    experiments={x['id']:x for x in ledger['experiments']}
    counts=json.loads((PAPER/'evidence/verified_parameter_counts_20261020.json').read_text())

    def parameter_count(experiment):
        record=experiments[experiment]
        if experiment.startswith('nemotron_'):
            return counts['nemotron']['unmerged_lora_total_parameters' if experiment=='nemotron_best_dev' else 'parameters']
        if experiment=='glm_nano_zero_shot':return counts['glm']['parameters']
        value=record['parameters']
        if experiment.startswith('cohere_lora_'):value+=record['trainable_parameters']
        if experiment=='parakeet_lora_step4600':value+=counts['parakeet_adapter']['parameters']
        return value
    mappings={
        'adapted.tex':['cohere_lora_epoch3','cohere_merged_epoch3','parakeet_lora_step4600',
            'parakeet_full_followup','parakeet_soap_22000','moonshine_medium_6500','tiny_gpu_epoch5'],
        'cpu_accuracy.tex':['tiny_cpu_final','native_26m','indra_1m_fitv3','native_5m_step97500'],
        'additional_models.tex':['qwen_base','qwen_step300','nemotron_baseline_dev','nemotron_best_dev',
            'moonshine_refinement_6000','moonshine_refinement_7500','native_2m_cpu']}
    verified_rows=[]
    for name,ids in mappings.items():
        actual_rows=rows(name)
        assert len(actual_rows)==len(ids),(name,len(actual_rows))
        for line,experiment in zip(actual_rows,ids):
            cells=[cell.strip() for cell in line.removesuffix('\\\\').split('&')]
            record=experiments[experiment]
            expected=[f"{record[key]:.2f}" for key in ('wer_percent','cer_percent')]
            assert cells[-2:]==expected,(name,experiment,cells[-2:],expected)
            assert cells[1]==f'{parameter_count(experiment)/1e6:,.2f}',(name,experiment,cells[1])
            verified_rows.append({'table':name,'experiment':experiment,'wer_cer_percent':expected})
    initial=[experiments[k] for k in ('cohere_base_matched','glm_nano_zero_shot','tiny_gpu_epoch0')]
    extras=json.loads((PAPER/'editorial_evidence.json').read_text())['additional_baseline_sources']
    initial.extend([
        {'wer_percent':100*extras[0]['values']['wer'],'cer_percent':100*extras[0]['values']['cer']},
        experiments['qwen_base'],
        {'wer_percent':100*extras[1]['values']['wer'],'cer_percent':100*extras[1]['values']['cer']},
        experiments['nemotron_baseline_dev']])
    for line,record in zip(rows('baselines.tex'),initial,strict=True):
        cells=[cell.strip() for cell in line.removesuffix('\\\\').split('&')]
        assert cells[-2:]==[f"{record[k]:.2f}" for k in ('wer_percent','cer_percent')]
    beam=json.loads((PAPER/'evidence/cohere_decoding_comparison_20261020.json').read_text())
    for line in rows('cohere_decoding.tex'):
        epoch,params,width,penalty,wer,cer=[c.strip() for c in line.removesuffix('\\\\').split('&')]
        record=next(c for c in beam['conditions'] if c['epoch']==int(epoch) and
            c['num_beams']==int(width) and c['length_penalty']==float(penalty))
        assert [wer,cer]==[f"{100*record['metrics'][k]:.4f}" for k in ('wer','cer')]
        assert params=='2,065.65'
    for line,record in zip(rows('streaming_latency.tex'),ledger['official_latency'],strict=True):
        cells=[c.strip() for c in line.removesuffix('\\\\').split('&')]
        expected=[]
        for metric in ('ttft','stable_ttft','ttlt'):
            expected.append('/'.join(f"{record[f'{metric}_{q}_ms']:,.0f}" for q in ('p50','p95')))
        assert cells[-3:]==expected,(cells,expected)
    for source,name in (
        ('comparison.json','cohere_decoding_comparison_20261020.json'),
        ('sample_report.json','cohere_decoding_sample_20261020.json'),
        ('package_verification_beam4_lp0.8.json','cohere_beam4_package_verification_20261020.json')):
        original=ROOT/'artifacts/cohere_decoding_local_20261020'/source
        assert sha(original)==sha(PAPER/'evidence'/name)
        sources.append({'source':str(original.relative_to(ROOT)),'sha256':sha(original),'matches':True})
    table_files=sorted((PAPER/'tables').glob('*.tex'))
    assert len(table_files)==7
    for path in table_files:
        text=path.read_text()
        assert text.count('\\begin{table}')==1 and text.count('\\end{table}')==1
        assert re.search(r'Params|Parameters|Base \(M\)',text),path
        assert not re.search(r'\b128\b',text),path
    assert not (PAPER/'tables.tex').exists()
    assert '\\input{tables}' not in (PAPER/'methodology.tex').read_text()
    aux=(PAPER/'neurips_2026.aux').read_text()
    assert re.search(r'\\newlabel\{main:end\}\{\{[^}]*\}\{7\}',aux)
    assert re.search(r'\\newlabel\{app:recipe\}\{\{A\}\{8\}',aux)
    log=(PAPER/'neurips_2026.log').read_text()
    assert not re.search(r'Overfull|undefined|LaTeX Warning:',log)
    report={'state':'verified','source_hashes':sources,'verified_existing_sources':len(sources),
        'verified_adapted_cpu_additional_rows':verified_rows,'baseline_rows_verified':len(initial),
        'beam_rows_verified':len(rows('cohere_decoding.tex')),
        'latency_rows_verified':len(rows('streaming_latency.tex')),
        'one_file_per_table':[str(p.relative_to(PAPER)) for p in table_files],
        'all_tables_have_parameter_counts':True,'memorization_sample_labels_in_tables':False,
        'main_pages_including_references':7,'appendix_start_page':8,
        'no_latex_layout_or_reference_warnings':True,
        'scope':'Checks recorded results and unchanged source artifacts; does not establish unrecorded Test/full-Dev scores or statistical significance'}
    target=PAPER/'evidence/human_revision_verification_20261020.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_hashes','verified_adapted_cpu_additional_rows')},indent=2))


if __name__=='__main__':main()

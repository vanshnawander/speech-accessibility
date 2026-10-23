"""CPU-only full-Dev SCTK error analysis and complete Train/Dev duration census."""
import json
from pathlib import Path
import modal
HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app=modal.App('sapc2-cohere-error-analysis-20261021')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
source=modal.Volume.from_name('research-release',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12').uv_pip_install('numpy==2.2.6','rapidfuzz==3.14.3').env({'PYTHONPATH':'/app'})
 .add_local_file(HERE/'scripts/evaluation/cohere_error_analysis_worker.py','/app/cohere_error_analysis_worker.py')
 .add_local_file(HERE/'SAPC-template/utils/compute_metrics.py','/app/compute_metrics_source.py'))

@app.function(image=image,cpu=8,memory=16384,timeout=4*3600,volumes={'/runs':runs,'/source':source},max_containers=1)
def analyze():
    from cohere_error_analysis_worker import run
    runs.reload();return run(runs.commit)

@app.local_entrypoint()
def main():
    result=analyze.remote()
    out=HERE/'artifacts/cohere_error_analysis_20261021';out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

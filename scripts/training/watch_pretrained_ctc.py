"""Read small committed Modal progress files without launching compute jobs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'submission'))
from modal_ipv4_cli import http_utils, ipv4_session
http_utils._http_client_with_tls = ipv4_session
import modal

PREFIX = 'experiments/compact_ctc_20261016_v1/pretrained_medium/'
FILES = ('training_launch_20261017.json', 'features_batched/progress.json',
         'data/teacher/targets_report.json', 'training/progress.json',
         'training/best.json', 'training/export.json', 'evaluation/report.json')


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',choices=('pretrained_medium','indra_ctc_1m'),default='pretrained_medium')
    args=parser.parse_args()
    prefix='experiments/compact_ctc_20261016_v1/'+args.experiment+'/'
    files=FILES if args.experiment=='pretrained_medium' else ('pipeline.json','data/audit.json','gpu_benchmark.json',
        'training/progress.json','training/best.json','training/export.json','evaluation/report.json')
    volume = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
    volume.hydrate()
    output = Path(__file__).resolve().parents[2] / ('artifacts/compact_ctc/'+args.experiment+'/live_status.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    def read(name):
        try:
            return name, json.loads(b''.join(volume.read_file(prefix+name)))
        except (FileNotFoundError, modal.exception.NotFoundError):
            return name, None
    deadline = time.monotonic()+8*3600
    with ThreadPoolExecutor(7) as pool:
        while time.monotonic() < deadline:
            values = dict(pool.map(read, files))
            output.with_suffix('.next').write_text(json.dumps(values, indent=2)+'\n')
            output.with_suffix('.next').replace(output)
            progress = values['training/progress.json'] or {}
            best = values['training/best.json'] or {}
            phase = (values[files[0]] or {}).get('phase')
            feature = values.get('features_batched/progress.json',values.get('data/audit.json')) or {}
            evaluation = values['evaluation/report.json'] or {}
            report = {'utc': time.strftime('%H:%M:%S', time.gmtime()), 'phase': phase,
                      'features': feature.get('records'), 'step': progress.get('step'),
                      'loss': progress.get('loss'), 'training_seconds': progress.get('elapsed_seconds'),
                      'gpu_mean': progress.get('gpu_utilization_mean_percent'),
                      'gpu_recent': progress.get('gpu_utilization_recent_mean_percent'),
                      'quick_dev': best.get('quick_dev'), 'accuracy': evaluation.get('accuracy')}
            print(json.dumps(report), flush=True)
            if phase in ('failed', 'complete'):
                break
            time.sleep(30)


if __name__ == '__main__':
    main()

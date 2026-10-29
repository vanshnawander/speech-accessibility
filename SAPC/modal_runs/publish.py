"""Publish checkpoints to public Hugging Face repos with a model card that lists the Dev evaluations.

    python modal_runs/publish.py --folder runs/rl_tiny_v1/checkpoints/step_0004446 --events runs/rl_tiny_v1/events.jsonl \
        --repo vanshnawander/sapc2-moonshine-tiny-rl --title "Moonshine Tiny, SAPC2 SFT + RL" \
        --extra "Full Dev (47,929 recordings), whole-recording decoding: greedy 18.62% / 12.77%, beam 4 16.72% / 11.55%"

    python modal_runs/publish.py --modal-run cohere_rl_v1 --repo vanshnawander/sapc2-cohere-transcribe-rl ...
        (uploads <run>/best from the Modal volume, through a Modal function; needs the deployed app)

    python modal_runs/publish.py --card-only --events runs/from_modal/m2s/events.jsonl --config runs/from_modal/m2s/config.json \
        --repo vanshnawander/sapc2-moonshine-m2s --title ... --extra ...        (rewrite the card only)

    ... --extra-file runs/evaluations/m2s_card_extra.md --upload-dir runs/evaluations/m2s_full_beam1:evaluations/full_dev_beam1
        (--extra-file: card section read from a file; --upload-dir SRC:DEST, repeatable: publish evaluation
         outputs such as predictions.csv and results.json next to the weights)

The card has: what the model is, how it was trained (from the run's config.json), a table of every
Dev-1000 evaluation in the run (quick scorer), the best checkpoint, and the license. Every
repo is public. Re-running updates the card and uploads only changed files.
"""
import argparse
import json
from pathlib import Path

SAPC = Path(__file__).resolve().parents[1]
LICENSES = {'moonshine': 'mit', 'cohere': 'cc-by-nc-4.0'}  # Moonshine is MIT; Cohere Transcribe is CC-BY-NC-4.0


def dev_table(events):
    rows = [e for e in events if e['event'] == 'dev_eval']
    if not rows:
        return 'No Dev evaluations recorded.'
    lines = ['| step | Dev-1000 WER | CER | best so far |', '|---:|---:|---:|:---:|']
    for e in rows:
        lines.append(f"| {e['step']} | {100*e['wer']:.2f}% | {100*e['cer']:.2f}% | {'yes' if e.get('new_best') else ''} |")
    return '\n'.join(lines)


def model_card(title, family, config, events, extra, source_note, public=False):
    best = min((e for e in events if e['event'] == 'dev_eval'), key=lambda e: e['wer'], default=None)
    recipe = {k: config.get(k) for k in ('objective', 'init', 'teacher', 'kd_weight', 'peak_lr', 'epochs', 'balanced',
                                          'balance_max_repeats', 'rl', 'policy', 'seed') if config.get(k) is not None}
    return f"""---
license: {LICENSES[family]}
language: en
library_name: transformers
tags: [automatic-speech-recognition, dysarthric-speech, speech-accessibility, sapc2, {family}]
---

# {title}

Fine-tuned for the Speech Accessibility Project Challenge 2 (SAPC2): English speech from
speakers with ALS, cerebral palsy, Down syndrome, Parkinson's disease and stroke.
{source_note}

{'## Evaluation' if public else '## Dev evaluations'}

{'The checkpoint was selected on a fixed 1,000-recording subset of the official Dev set; the scores below are on the full Dev set (47,929 recordings). Scores use the competition normalizer against the better of the two references; they are within about 0.1 points of the official SCTK scorer on the same predictions.' if public else 'Dev-1000 is a fixed 1,000-recording subset of the official Dev set (ids chosen by hash). Scores use the competition normalizer against the better of the two references; they are within about 0.1 points of the official SCTK scorer on the same predictions.'}
{'' if public else (('Best: step ' + str(best['step']) + ' at ' + f"{100*best['wer']:.2f}% WER / {100*best['cer']:.2f}% CER.") if best else '')}

{'' if public else dev_table(events)}

{extra}

## Training recipe

```json
{json.dumps(recipe, indent=2)}
```

Optimizer: blocked SOAP (Adam in a Shampoo eigenbasis), FP32 weights with BF16 autocast.
Code: the `moonshine` package in the project repository (training, distillation, RL and
evaluation), with resumable checkpoints.

## Files

Hugging Face format (`config.json`, `model.safetensors`, tokenizer/processor files). Load with
`transformers` (`MoonshineForConditionalGeneration` or `CohereAsrForConditionalGeneration`).
"""


def publish_local(folder, events_path, config_path, repo, title, family, extra, source_note, card_only=False,
                  upload_dirs=(), public=False, delete_paths=()):
    """upload_dirs: (local folder, path in the repo) pairs published alongside the weights."""
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type='model', exist_ok=True, private=False)
    events = [json.loads(l) for l in Path(events_path).open()] if events_path and Path(events_path).exists() else []
    config = json.loads(Path(config_path).read_text()) if config_path and Path(config_path).exists() else {}
    card = model_card(title, family, config, events, extra, source_note, public)
    while '\n\n\n' in card:  # a public card leaves blank lines where the Dev table would have been
        card = card.replace('\n\n\n', '\n\n')
    for path in delete_paths:  # e.g. an evaluations/ folder with per-recording outputs that should not stay public
        try:
            api.delete_folder(path_in_repo=path, repo_id=repo, repo_type='model')
            print(f'deleted {path}/ from {repo}')
        except Exception as error:
            print(f'nothing to delete at {path}/ ({type(error).__name__})')
    if not card_only:
        api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type='model',
                          ignore_patterns=['trainer.pt', '*.next', 'best.json'])
    for source, destination in upload_dirs:
        api.upload_folder(folder_path=str(source), path_in_repo=destination, repo_id=repo, repo_type='model')
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo='README.md', repo_id=repo, repo_type='model')
    print(f"{'updated card of' if card_only else 'published'} {folder} -> https://huggingface.co/{repo}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--folder', type=Path, default=Path('.'), help='local checkpoint folder (not needed with --card-only)')
    parser.add_argument('--modal-run', help='name of a run on the Modal volume: uploads its best/ folder')
    parser.add_argument('--events', type=Path, help='events.jsonl of the run (for the Dev table)')
    parser.add_argument('--config', type=Path, help='config.json of the run')
    parser.add_argument('--repo', required=True)
    parser.add_argument('--title', required=True)
    parser.add_argument('--family', default='moonshine', choices=('moonshine', 'cohere'))
    parser.add_argument('--extra', default='', help='extra markdown for the card, e.g. full-Dev results')
    parser.add_argument('--source-note', default='')
    parser.add_argument('--modal-folder', help='explicit checkpoint folder on the volume (with --modal-run for the card data)')
    parser.add_argument('--card-only', action='store_true', help='rewrite README.md of an existing repo; upload no weights')
    parser.add_argument('--extra-file', type=Path, help='markdown file appended to the card (after --extra)')
    parser.add_argument('--upload-dir', action='append', default=[], metavar='SRC:DEST',
                        help='local folder to publish at DEST inside the repo (repeatable)')
    parser.add_argument('--public', action='store_true',
                        help='card without per-step Dev tables (only the full-Dev sections given via --extra/--extra-file)')
    parser.add_argument('--delete-path', action='append', default=[], help='folder to remove from the repo (repeatable)')
    args = parser.parse_args()
    if args.extra_file:
        args.extra = (args.extra + '\n\n' if args.extra else '') + (SAPC / args.extra_file).read_text()
    upload_dirs = []
    for item in args.upload_dir:
        source, _, destination = item.partition(':')
        if not destination:
            raise ValueError(f'--upload-dir needs SRC:DEST, got {item!r}')
        upload_dirs.append((SAPC / source, destination))
    if args.modal_run:
        import modal
        from huggingface_hub import get_token
        publish = modal.Function.from_name('sapc-moonshine', 'publish_run')
        print(publish.remote(args.modal_run, args.repo, args.title, args.family, args.extra, args.source_note, get_token(),
                             args.modal_folder))
    else:
        folder = SAPC / args.folder
        events = SAPC / args.events if args.events else folder.parent.parent / 'events.jsonl'
        config = SAPC / args.config if args.config else folder.parent.parent / 'config.json'
        if args.card_only and not args.events:
            events = Path('/nonexistent')
        publish_local(folder, events, config, args.repo, args.title, args.family, args.extra, args.source_note, args.card_only,
                      upload_dirs, args.public, args.delete_path)


if __name__ == '__main__':
    main()

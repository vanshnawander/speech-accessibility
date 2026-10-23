"""Verify missing paper counts using pinned public metadata and tensor headers.

Reads pinned metadata and safetensors headers. Uses the saved full byte-range
hash comparison to verify GLM embedding/output weight sharing.
Constructs model skeletons on the meta device: no weight/GPU allocation.
"""
import hashlib
import json
import math
from pathlib import Path

import requests
import torch
import transformers
from transformers import initialization
from transformers import (GlmAsrConfig, GlmAsrForConditionalGeneration,
                          NemotronAsrStreamingConfig, NemotronAsrStreamingForRNNT)

ROOT = Path(__file__).resolve().parent


def read_range(url, start, size):
    url += f'?download=true&parameter_audit_offset={start}&size={size}'
    with requests.get(url, headers={'Range': f'bytes={start}-{start+size-1}'},
                      stream=True, timeout=60) as response:
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError('Server ignored range; refusing whole-weight download')
        assert response.headers['Content-Range'].startswith(f'bytes {start}-')
        data = response.raw.read(size + 1)
        assert len(data) == size
        return data


def main():
    reports = {}
    for name, Config, Model in (
        ('glm', GlmAsrConfig, GlmAsrForConditionalGeneration),
        ('nemotron', NemotronAsrStreamingConfig, NemotronAsrStreamingForRNNT),
    ):
        repo = json.loads((ROOT / f'{name}_repository.json').read_text())
        config_bytes = (ROOT / f'{name}_config.json').read_bytes()
        config_dict = json.loads(config_bytes)
        url = f"https://huggingface.co/{repo['id']}/resolve/{repo['sha']}/model.safetensors"
        size = int.from_bytes(read_range(url, 0, 8), 'little')
        assert 0 < size < 2_000_000
        header_bytes = read_range(url, 8, size)
        header = json.loads(header_bytes)
        (ROOT / f'{name}_safetensors_header.json').write_text(json.dumps(header, indent=2) + '\n')
        tensors = {k: v for k, v in header.items() if k != '__metadata__'}
        if name == 'glm':
            # Official Transformers conversion_mapping.py: qwen2_audio mapping,
            # also used by glmasr (MODEL_TO_CONVERSION_PATTERN).
            def canonical(key):
                if key.startswith('language_model.model.'):
                    return key.replace('language_model.model.', 'model.language_model.', 1)
                if key == 'language_model.lm_head.weight':
                    return 'lm_head.weight'
                if key.startswith(('audio_tower.', 'multi_modal_projector.')):
                    return 'model.' + key
                return key
            tensors = {canonical(k): v for k, v in tensors.items()}
        serialized_numel = sum(math.prod(v['shape']) for v in tensors.values())
        with torch.device('meta'), initialization.no_tie_weights():
            model = Model(Config.from_dict(config_dict))
        params = {k: p.numel() for k, p in model.named_parameters()}
        assert params.keys() == tensors.keys(), 'Checkpoint/meta parameter names differ after official key conversion'
        assert all(params[k] == math.prod(tensors[k]['shape']) for k in params)
        assert sum(params.values()) == serialized_numel == repo['safetensors']['total']
        report = {
            'repo_id': repo['id'], 'revision': repo['sha'],
            'parameters': serialized_numel, 'millions': serialized_numel / 1e6,
            'method': 'Safetensors shape products, cross-checked against all named parameters of an untied meta-device skeleton; buffers excluded',
            'config_sha256': hashlib.sha256(config_bytes).hexdigest(),
            'header_sha256': hashlib.sha256(header_bytes).hexdigest(),
            'weights_sha256': next(s['lfs']['sha256'] for s in repo['siblings'] if s['rfilename'] == 'model.safetensors'),
            'transformers_version': transformers.__version__,
            'torch_version': torch.__version__,
            'parameter_components': {},
        }
        for key, count in params.items():
            component = '.'.join(key.split('.')[:2]) if name == 'glm' else key.split('.')[0]
            report['parameter_components'][component] = report['parameter_components'].get(component, 0) + count
        if name == 'glm':
            equality = json.loads((ROOT / 'glm_embedding_equality.json').read_text())
            assert equality['fully_equal']
            assert equality['repo_id'] == repo['id'] and equality['revision'] == repo['sha']
            assert equality['weights_sha256'] == report['weights_sha256']
            assert len({x['sha256'] for x in equality['results']}) == 1
            assert {x['key'] for x in equality['results']} == {'language_model.lm_head.weight', 'language_model.model.embed_tokens.weight'}
            # from_pretrained ties these equal weights in the evaluated version.
            with torch.device('meta'):
                tied_model = Model(Config.from_dict(config_dict))
            unique = sum(p.numel() for p in tied_model.parameters())
            assert unique == serialized_numel - 121_372_672
            report['serialized_tensor_elements'] = serialized_numel
            report['parameters'] = unique
            report['millions'] = unique / 1e6
            report['embedding_output_weights_are_equal'] = True
            report['embedding_equality_evidence'] = equality
            report['weight_sharing_note'] = ('The checkpoint stores the same 121372672-element embedding twice. '
                'Full byte-range hashes establish equality; Transformers 5.16.1 from_pretrained ties both '
                'equal weights (modeling_utils.PreTrainedModel.tie_weights). Runtime unique parameters '
                'are 2136470528, versus 2257843200 serialized tensor elements. The meta-device count '
                'with normal weight tying matches the runtime architecture.')
            report['method'] = 'Unique registered parameters with verified checkpoint weight sharing, cross-checked against safetensors shapes and the evaluated Transformers loader'
            report['parameter_components_before_weight_sharing'] = report.pop('parameter_components')
            del tied_model
        if name == 'nemotron':
            stage = json.loads((ROOT.parents[2] / 'artifacts/streaming_parakeet/stage_report.json').read_text())
            assert report['weights_sha256'] == stage['sha256']['model.safetensors']
            assert report['config_sha256'] == stage['sha256']['config.json']
            added = sum(16 * sum(p.shape) for k, p in model.named_parameters() if k.endswith(('q_proj.weight', 'v_proj.weight')))
            report['lora_rank16_added_parameters'] = added
            report['unmerged_lora_total_parameters'] = serialized_numel + added
        reports[name] = report
        del model
    output = ROOT.parent / 'verified_parameter_counts_20261020.json'
    output.write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps({k: {'parameters': v['parameters'], 'millions': v['millions']} for k, v in reports.items()}, indent=2))


if __name__ == '__main__':
    main()

"""Per-group waveform augmentation for the Lhotse dataloader.

The high-WER groups (CP, DS) are oversampled 2-3x by --group-shares; without augmentation those
repeats are identical audio, which rewards memorising the training speakers rather than
generalising to new ones. This registers a NeMo data type "nemo_aug": a NeMo manifest whose cuts are
drawn as the original (probability `orig`) or with ONE perturbation chosen uniformly among
  - speed factors (Lhotse resampling: rate AND pitch/formants change -> new "speaker"),
  - tempo factors (WSOLA: rate only, pitch kept -> slower/faster articulation),
  - volume factors.
Perturbations are lazy Lhotse transforms applied when the audio is loaded (in dataloader workers).
Groups not listed keep type "nemo" (no waveform augmentation). SpecAugment still applies to all.
"""
from nemo.collections.common.data.lhotse.cutset import data_type_parser, read_nemo_manifest

DEFAULT = {'speed': [0.85, 0.9, 1.1, 1.15], 'tempo': [], 'volume': [0.5, 1.6], 'orig': 0.4}  # tempo needs torchaudio sox (gone in 2.9)


class RandomPerturb:
    """Per drawn cut: keep it (probability `orig`) or apply ONE perturbation chosen uniformly.
    A lazy map, so an utterance is never duplicated into several variants close together."""

    def __init__(self, speed, tempo, volume, orig, seed):
        import random
        self.ops = [('speed', float(f)) for f in speed] + [('tempo', float(f)) for f in tempo] + \
                   [('volume', float(f)) for f in volume]
        self.orig, self.rng = float(orig), random.Random(seed)

    def __call__(self, cut):
        if not self.ops or self.rng.random() < self.orig:
            return cut
        kind, f = self.ops[self.rng.randrange(len(self.ops))]
        if kind == 'speed':
            return cut.perturb_speed(f, affix_id=True)
        if kind == 'tempo':
            return cut.perturb_tempo(f, affix_id=True)
        return cut.perturb_volume(f, affix_id=True)


@data_type_parser(['nemo_aug'])
def read_nemo_aug(config):
    import os
    base = {k: v for k, v in dict(config).items() if not k.startswith('aug_')}
    base['type'] = 'nemo'
    cuts, is_tarred = read_nemo_manifest(type(config)(base) if not isinstance(config, dict) else base)
    seed = int(os.environ.get('SLURM_JOB_ID') or 0) % (2 ** 31) + hash(str(config.get('manifest_filepath'))) % 1000
    fn = RandomPerturb(config.get('aug_speed', []), config.get('aug_tempo', []), config.get('aug_volume', []),
                       config.get('aug_orig', 0.4), seed)
    return cuts.map(fn), is_tarred


def entry(manifest, weight, spec=None):
    spec = {**DEFAULT, **(spec or {})}
    return {'type': 'nemo_aug', 'manifest_filepath': manifest, 'weight': weight,
            'aug_speed': list(spec['speed']), 'aug_tempo': list(spec['tempo']),
            'aug_volume': list(spec['volume']), 'aug_orig': spec['orig']}


def parse(arg):
    """'cp,ds' or 'cp,ds;speed=0.9,1.1;tempo=0.85,1.15;orig=0.4' -> (groups, spec)."""
    parts = [p for p in arg.split(';') if p.strip()]
    groups = [g.strip() for g in parts[0].split(',') if g.strip()]
    spec = {}
    for p in parts[1:]:
        k, v = p.split('=', 1)
        k = k.strip()
        spec[k] = float(v) if k == 'orig' else [float(x) for x in v.split(',') if x.strip()]
    return groups, spec

"""Refit validation-selected static donors from cached keys, without loading a language model."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment import DATA, Static, eval_sets, llm_dir, procrustes


def export(run):
    results = json.loads((run / 'results.json').read_text(encoding='utf8'))
    info = results['info']
    recipient = info['recipient']
    facts, _, split, pairs, _ = eval_sets(info['statics'], (recipient, info['llm_donor']),
                                          info['mode'], info['seed'])
    if len(split['train']) != info['n_train'] or any(
            [list(p) for p in rows] != results['pairs'][part] for part, rows in pairs.items()):
        raise ValueError(f'{run.name}: splits do not match the saved experiment')
    keys = np.load(Path(llm_dir(info['mode'])) / recipient / 'keys.npy', mmap_mode='r')
    out = Path(DATA) / 'maps' / run.name
    out.mkdir(parents=True, exist_ok=True)
    train = [facts[i] for i in split['train']]
    for name in info['statics']:
        donor, layer = results['test'][name]['cfg'].split('|')
        k = int(donor.split('@')[1])
        X = Static(name, k)(train)
        Y = keys[split['train'], int(layer), :].astype(np.float64)
        source, target, rotation, scale = procrustes(X, Y)
        np.savez(out / f'{name}.npz', source_mean=source, target_mean=target,
                 rotation=rotation, scale=scale, layer=int(layer), recipient=recipient)
    print(run.name, len(train), 'training facts;', len(info['statics']), 'maps', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path, help='Run directories, e.g. runs/exp_qwen_main')
    for path in parser.parse_args().runs:
        export(path)

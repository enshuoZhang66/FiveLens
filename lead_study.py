"""Reproduce the leader's CoOp study without changing runs/classroom."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from lab import prompt
from lab.core import K, NAMES, jsonout, load, seed
from lab.lead_data import build_bank
from lab.report import output_csv

BUDGETS = (4, 16, 32)
SEEDS = (42, 11, 37, 89)
SOURCE = Path('runs/classroom')
ASSETS = Path('assets')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(history):
    # Step zero is the initial template, never a trained candidate.
    return max(history[1:], key=lambda item: (item[2], -item[0]))[0]


def support_draw(base, pool, s):
    """Match sweep.py: fixed 64-shot prefix, then sample 16 images per class."""
    if s == 42:
        return base
    rng = np.random.default_rng(s)
    take = np.concatenate([rng.permutation(64)[:16] + i * 64 for i in range(K)])
    d = dict(base)
    for key in ('f', 'y', 'rows'):
        d[key] = base[key].clone()
        d[key][base['split']['support']] = pool[key][take]
    if len(d['rows'].unique()) != len(base['rows']):
        raise ValueError('Overlapping samples in support draw')
    return d


def train(runs, out, base, cfg):
    pool = load(out / 'pool64.pt')
    lock, curves, selection, support = {}, [], [], []
    feature_id = digest(SOURCE / 'features.pt')
    for s in SEEDS:
        d = support_draw(base, pool, s)
        for i in d['split']['support'].tolist():
            support.append(dict(seed=s, train_id=int(d['rows'][i]), label=NAMES[int(d['y'][i])]))
        progress, candidates = None, {}
        for n in BUDGETS:
            path = runs / f'lead{n}' if s == 42 else out / f'seed{s}' / f'lead{n}'
            config = dict(cfg, prompt_steps=n)
            if s == 42:
                if not path.exists():
                    subprocess.run([sys.executable, 'fork.py', 'lead', str(path), f'prompt_steps={n}'], check=True)
                if read(path / 'config.json') != config or digest(path / 'features.pt') != feature_id:
                    raise ValueError(f'Inconsistent branch {path}')
                if not (path / 'prompt.pt').exists():
                    subprocess.run([sys.executable, 'run.py', 'lead', '--out', str(path),
                                    '--config', str(path / 'config.json')], check=True)
                manifest = read(path / 'manifest.json')
                if manifest['config'] != config or 'lead' not in manifest['done']:
                    raise ValueError(f'Incomplete branch {path}')
            else:
                path.mkdir(parents=True, exist_ok=True)
                seed(s)
                prompt.run(d, path, config, 'cpu', ASSETS)
                jsonout(dict(config=config, resample_seed=s), path / 'config.json')
            model = load(path / 'prompt.pt')
            record = model['history']
            if len(record) != n + 1 or select(record) != model['step']:
                raise ValueError('Incorrect validation selection')
            if progress is not None:
                np.testing.assert_allclose(record[:len(progress)], progress, atol=1e-6, rtol=0)
            progress = record
            audit = model['audit']
            if (audit['shape'] != [4, 512] or audit['classes'] != NAMES[:K] or
                    audit['eot'] != [7] * K or audit['length'] != 8 or audit['causal_blocks'] != 12):
                raise ValueError('Unexpected token layout')
            val = d['split']['val']
            def correct(w):
                return int(((d['f'][val] @ w.T).argmax(1) == d['y'][val]).sum())
            counts = {m: correct(w) for m, w in model['weights'].items()}
            step = model['step']
            assert counts['CoOp'] == round(record[step][2] * len(val))
            assert correct(model['terminal']) == round(record[-1][2] * len(val))
            candidates[n] = dict(step=step, validation=counts, sha256=digest(path / 'prompt.pt'),
                                 file=(path / 'prompt.pt').relative_to(runs).as_posix(), audit=audit)
            curve = [dict(seed=s, budget=n, step=i, train_loss=loss, val_accuracy=acc,
                          selected=int(i == step)) for i, loss, acc in record]
            output_csv(path / 'validation.csv', curve)
            curves.extend(curve)
            selection.append(dict(seed=s, budget=n, step=step, val_n=len(val),
                                  val_correct=counts['CoOp'], val_accuracy=record[step][2],
                                  terminal_val=record[-1][2], terminal_loss=record[-1][1],
                                  seconds=model['seconds'], init_error=audit['init_max_error']))
        best = max(BUDGETS, key=lambda n: (candidates[n]['validation']['CoOp'], -n))
        val = candidates[best]['validation']
        lock[s] = dict(budget=best, step=candidates[best]['step'], branch=max(val, key=val.get),
                       candidates=candidates)
        print('Validation choice', s, best, lock[s]['step'], val, flush=True)
    output_csv(out / 'validation.csv', curves)
    output_csv(out / 'selection.csv', selection)
    output_csv(out / 'support.csv', support)
    jsonout(dict(choices=lock, features_sha256=feature_id, python=platform.python_version(),
                 torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                 prompt_sha256=digest(Path('lab/prompt.py'))), out / 'lock.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['bank', 'train', 'evaluate', 'all'], default='all', nargs='?')
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu', help='image encoding only')
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = read(SOURCE / 'manifest.json')['config']
    base = load(SOURCE / 'features.pt')
    out = args.runs / 'lead_study'
    if args.stage == 'all' and any(p.exists() for p in
            [out] + [args.runs / f'lead{n}' for n in BUDGETS]):
        parser.error('Use a new --runs directory for a full replay.')
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ('bank', 'all'):
        jsonout(build_bank(base, cfg, ASSETS, args.device, out), out / 'bank.json')
    if args.stage in ('train', 'all'):
        train(args.runs, out, base, cfg)
    if args.stage in ('evaluate', 'all'):
        from lab.lead_eval import evaluate
        lock = read(out / 'lock.json')
        if lock['features_sha256'] != digest(SOURCE / 'features.pt'):
            raise ValueError('Feature bank changed after validation')
        if lock['prompt_sha256'] != digest(Path('lab/prompt.py')):
            raise ValueError('Prompt code changed after validation')
        evaluate(args.runs, out, base, cfg, lock['choices'])


if __name__ == '__main__':
    main()

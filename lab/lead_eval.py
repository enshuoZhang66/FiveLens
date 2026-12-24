"""Compare locked prompt heads using identical images and paired differences."""
import hashlib
import time

import numpy as np
import torch

from lab.core import CN, jsonout, load
from lab.data import TEMPLATES
from lab.metrics import metrics
from lab.report import output_csv
from shift import shift_metrics


def paired_counts(pred, ref, truth):
    new, old = pred == truth, ref == truth
    gain, loss = int((new & ~old).sum()), int((old & ~new).sum())
    n = len(truth)
    # An image-paired accuracy difference only takes the values +1, -1 and 0.
    # Resampling these three counts is equivalent to sampling n paired images.
    p = np.array([gain, loss, n - gain - loss]) / n
    draws = np.random.default_rng(42).multinomial(n, p, size=3000)
    lo, hi = np.quantile((draws[:, 0] - draws[:, 1]) / n, [.025, .975])
    return dict(n=n, gained=gain, lost=loss, delta=(gain - loss) / n, lo=lo, hi=hi)


def compare(heads, bank, base, cfg):
    y, f = bank['y'], bank['features']
    cal, ood = [base['f'][base['split'][k]] for k in ('cal', 'ood')]
    scores, predictions = [], {}
    for condition, emb in f.items():
        pred = {}
        for name, w in heads.items():
            sim = emb @ w.T
            stat = shift_metrics(sim, f['clean'] @ w.T, cal @ w.T, ood @ w.T, y, cfg['retain'])
            m = metrics(sim * base['scale'], y)
            pred[name] = sim.argmax(1)
            scores.append(dict(model=name, condition=condition, **stat, n=len(y),
                               correct=int((pred[name] == y).sum()), macro_f1=m['f1'], ece=m['ece']))
        predictions[condition] = pred
    return scores, predictions


def trace(bank, predictions, selected):
    cases, rows = [], []
    for cond, pred in predictions.items():
        for i, row in enumerate(bank['rows'].tolist()):
            y = int(bank['y'][i])
            entry = dict(cifar_test_id=row - 50000, global_row=row, condition=cond, truth=CN[y])
            entry.update({name: CN[int(v[i])] for name, v in pred.items()})
            rows.append(entry)
            clean = int(predictions['clean'][selected][i])
            coop = int(pred[selected][i])
            for label, old in [('Zero', int(pred['Zero'][i])), ('Templates', int(pred['Templates'][i])),
                               ('CoOp_clean', clean)]:
                if old == y and coop != y:
                    cases.append(dict(cifar_test_id=row - 50000, global_row=row, condition=cond,
                                      reference=label, truth=CN[y], before=CN[old], after=CN[coop]))
    return rows, cases


@torch.no_grad()
def evaluate(runs, out, base, cfg, choices):
    start = time.perf_counter()
    banks = {k: load(out / (k + '.pt')) for k in ('classroom', 'holdout')}
    if torch.isin(banks['holdout']['rows'], base['rows']).any():
        raise ValueError('Test set overlap')
    summary, pairs, repeated, by_class = [], [], [], []
    for s, lock in choices.items():
        main = s == '42'
        selected = 'CoOp' + str(lock['budget'])
        heads, branches = {}, {}
        for b, info in lock['candidates'].items():
            path = runs / info['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
                raise ValueError(f'Changed checkpoint after validation: {path}')
            p = load(path)
            branches[b] = path.parent
            if not heads:
                heads.update(Zero=p['weights']['Zero'], Templates=p['weights']['Templates'])
                if main:
                    heads.update({f'T{i+1}': w for i, w in enumerate(base['texts'][1:], 1)})
            heads['CoOp' + b] = p['weights']['CoOp']
            if main:
                heads['Last' + b] = p['terminal']
        for split, bank in banks.items():
            scores, predictions = compare(heads, bank, base, cfg)
            for r in scores:
                if r['model'].startswith('CoOp'):
                    repeated.append(dict(split=split, seed=s, budget=int(r['model'][4:]),
                                         step=lock['candidates'][r['model'][4:]]['step'],
                                         selected=int(r['model'] == selected), **r))
            if not main:
                continue
            summary.extend([dict(split=split, **r) for r in scores])
            y = bank['y']
            for cond, pred in predictions.items():
                for name in ('CoOp4', 'CoOp16', 'CoOp32'):
                    for ref in ('Zero', 'Templates'):
                        pairs.append(dict(split=split, condition=cond, model=name, reference=ref,
                                          **paired_counts(pred[name], pred[ref], y)))
                for i, label in enumerate(CN[:6]):
                    mask = y == i
                    by_class.append(dict(split=split, condition=cond, truth=label, n=int(mask.sum()),
                                         **{k: int((v[mask] == i).sum()) for k, v in pred.items()}))
            rows, failures = trace(bank, predictions, selected)
            output_csv(out / f'{split}_predictions.csv', rows)
            output_csv(out / f'{split}_failures.csv', failures)
            for b, dest in branches.items():
                rename = {'Zero': TEMPLATES[0], 'Templates': 'Templates', 'CoOp' + b: 'CoOp'}
                rename.update({f'T{i}': t for i, t in enumerate(TEMPLATES[1:], 2)})
                shift = [dict(r, model=rename[r['model']]) for r in scores if r['model'] in rename]
                output_csv(dest / ('shift.csv' if split == 'classroom' else 'shift_holdout.csv'), shift)
        print('Evaluated support seed', s, 'selected', selected, flush=True)
    output_csv(out / 'shift.csv', summary)
    output_csv(out / 'paired.csv', pairs)
    output_csv(out / 'repeats.csv', repeated)
    output_csv(out / 'per_class.csv', by_class)
    jsonout(dict(seconds=round(time.perf_counter() - start, 3), bootstrap=3000, seed=42,
                 template_mapping=dict(zip(['Zero', 'T2', 'T3', 'T4'], TEMPLATES))), out / 'evaluation.json')

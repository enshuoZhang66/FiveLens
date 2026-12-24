"""Leader selection and paired-evaluation tests, including optional real checkpoints."""
import csv
import os
import unittest
from pathlib import Path

import torch

from lab.core import load, K, NAMES
from lab.lead_eval import paired_counts
from lab.data import tokens, TEMPLATES
from lead_study import BUDGETS, read, select, digest
from shift import conditions


class Protocol(unittest.TestCase):
    def test_earliest_trained_step(self):
        self.assertEqual(select([[0, 1, 1.0], [1, .7, .5], [2, .5, .8], [3, .4, .8]]), 2)

    def test_pair_direction(self):
        y = torch.tensor([0, 0, 0, 0])
        a = torch.tensor([0, 1, 0, 0])
        b = torch.tensor([1, 0, 0, 1])
        r = paired_counts(a, b, y)
        self.assertEqual((r['gained'], r['lost'], r['delta']), (2, 1, .25))
        self.assertEqual(paired_counts(a, a, y)['hi'], 0.)

    def test_template_tokens(self):
        ids = tokens([TEMPLATES[0].format(n) for n in NAMES[:K]], 'cpu')
        self.assertEqual(ids.argmax(1).tolist(), [7] * K)
        self.assertEqual(ids[:, 5].unique().numel(), K)
        self.assertTrue(torch.equal(ids[:, 1:5], ids[:1, 1:5].expand(K, -1)))
        self.assertTrue((ids[:, 7] == 49407).all())

    def test_shift(self):
        x = torch.rand(3, 3, 32, 32)
        c = conditions(x)
        torch.testing.assert_close(c['clean'], x)
        torch.testing.assert_close(c['dim'], .4*x)
        torch.testing.assert_close(c['gray'][:, 0], c['gray'][:, 2])
        torch.testing.assert_close(c['blur'][:, :, 2, 2], x[:, :, :5, :5].mean((-2, -1)))


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ.get('FIVELENS_LEAD_RUNS', 'runs'))
        cls.out = cls.root / 'lead_study'
        if not (cls.out / 'lock.json').exists():
            raise unittest.SkipTest('Run lead_study.py first')
        cls.lock = read(cls.out / 'lock.json')

    def test_selection(self):
        self.assertEqual(self.lock['features_sha256'], digest(Path('runs/classroom/features.pt')))
        for choice in self.lock['choices'].values():
            cand = choice['candidates']
            self.assertEqual(choice['budget'], max(BUDGETS, key=lambda b: cand[str(b)]['validation']['CoOp']))
            for item in cand.values():
                path = self.root / item['file']
                self.assertEqual(digest(path), item['sha256'])
                p = load(path)
                self.assertEqual(p['step'], select(p['history']))
                self.assertEqual(tuple(p['ctx'].shape), (4, 512))
                self.assertEqual(p['params'], 2048)
                self.assertLessEqual(p['audit']['init_max_error'], 1e-4)
                self.assertEqual(p['audit']['causal_blocks'], 12)
                self.assertEqual(list(p['weights']), ['Zero', 'Templates', 'CoOp'])

    def test_predictions(self):
        with (self.out / 'shift.csv').open(encoding='utf-8-sig') as fp:
            stats = list(csv.DictReader(fp))
        with (self.out / 'paired.csv').open(encoding='utf-8-sig') as fp:
            pairs = list(csv.DictReader(fp))
        rows = []
        for split, n in [('classroom', 288), ('holdout', 5712)]:
            bank = load(self.out / (split + '.pt'))
            rows.append(bank['rows'])
            self.assertEqual(torch.bincount(bank['y']).tolist(), [n // K] * K)
            for cond, features in bank['features'].items():
                predictions = {}
                for b in BUDGETS:
                    p = load(self.root / f'lead{b}' / 'prompt.pt')
                    for key, w in p['weights'].items():
                        predictions[key + str(b) if key == 'CoOp' else key] = (features @ w.T).argmax(1)
                    predictions[f'Last{b}'] = (features @ p['terminal'].T).argmax(1)
                for r in stats:
                    if r['split'] == split and r['condition'] == cond and r['model'] in predictions:
                        self.assertEqual(int(r['correct']), int((predictions[r['model']] == bank['y']).sum()))
                for r in pairs:
                    if r['split'] == split and r['condition'] == cond:
                        a = predictions[r['model']] == bank['y']
                        b = predictions[r['reference']] == bank['y']
                        self.assertEqual(int(r['gained']), int((a & ~b).sum()))
                        self.assertEqual(int(r['lost']), int((~a & b).sum()))
        self.assertEqual(torch.cat(rows).unique().numel(), 6000)

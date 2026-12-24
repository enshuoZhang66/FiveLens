"""A module checks. The full result suite also works on a fresh clone without CLIP assets."""
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from lab.a_bank import CONFIG, digest, conditions
from lab.a_eval import pair, read
from lab.adapt import LoRA, Adapter, cache_logits
from lab.core import count, norm, load, CN


class Mechanics(unittest.TestCase):
    def test_equal_budget_and_merge(self):
        torch.manual_seed(9)
        m=LoRA(torch.randn(768,512),8,16)
        self.assertEqual(count(m),10240)
        self.assertEqual(count(Adapter(512,10,.25)),10240)
        x=torch.randn(6,768)
        torch.testing.assert_close(m(x),norm(x@m.w))
        with torch.no_grad():
            m.B.normal_(std=.01)
        torch.testing.assert_close(m(x),norm(x@m.merged()),atol=1e-5,rtol=1e-4)

    def test_cache_direction(self):
        x=torch.eye(6)
        y=torch.arange(6).flip(0)
        self.assertTrue(torch.equal(cache_logits(x,x,y,20).argmax(1),y))

    def test_blur_and_gray(self):
        x=torch.randint(0,256,(2,3,32,32)).float()
        c=conditions(x)
        torch.testing.assert_close(c['gray'][:,0],c['gray'][:,1])
        torch.testing.assert_close(c['blur'][:,:,2,2],x[:,:,:5,:5].mean((2,3)))
        torch.testing.assert_close(c['dim'],x*.4)

    def test_pairing(self):
        r=pair(torch.tensor([0,0,1]),torch.tensor([1,1,0]),torch.zeros(3),
               dict(bootstrap=200,bootstrap_seed=0))
        self.assertEqual((r['gain'],r['loss']),(2,1))


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=Path(os.environ.get('FIVELENS_A_RESULTS','experiments/A/results'))
        cls.scores=read(cls.out/'scores.csv')
        cls.sel=read(cls.out/'selection.csv')
        cls.pred=read(cls.out/'predictions.csv')
        cls.cfg=json.loads(CONFIG.read_text())

    def test_protocol_hash(self):
        lock=json.loads((self.out/'lock.json').read_text())
        self.assertEqual(lock['config'],digest(CONFIG))
        self.assertEqual(len(lock['models']),21)

    def test_split_and_ids(self):
        ids={}
        for r in self.pred:
            ids.setdefault(r['split'],[]).append(int(r['test_id']))
        self.assertEqual(len(set(ids['clean'])),1200)
        self.assertTrue(set(ids['clean']).isdisjoint(ids['public']))
        self.assertEqual(len(set(ids['public'])),288)
        for k in ('gray','blur','dim'):
            self.assertEqual(ids['clean'],ids[k])
        d=load(Path('runs/classroom/features.pt'))
        held={int(i) for k,x in d['split'].items() if k!='support' for i in d['rows'][x]}
        groups={}
        for r in read(self.out/'support.csv'):
            idx=int(r['row'])
            self.assertTrue(0<=idx<50000 and idx not in held)
            groups.setdefault((r['draw'],r['shots']),set()).add(idx)
        for (s,n),v in groups.items():
            self.assertEqual(len(v),6*int(n))
            self.assertTrue(v<=groups[s,'16'])

    def test_earliest_best(self):
        hist={}
        for r in read(self.out/'validation.csv'):
            hist.setdefault((r['draw'],r['shots'],r['model']),[]).append(r)
        self.assertEqual(len(hist),168)
        for x in self.sel:
            if x['model']=='Tip':
                continue
            seq=hist[x['draw'],x['shots'],x['model']]
            self.assertEqual(len(seq),65)
            win=max(seq,key=lambda r:int(r['val_correct']))
            self.assertEqual((win['step'],win['val_correct']),(x['step'],x['val_correct']))

    def test_grid_and_cache(self):
        grid=read(self.out/'tip_grid.csv')
        self.assertEqual(len(grid),630)
        for x in self.sel:
            if x['model']!='Tip':
                continue
            pool=[v for v in grid if v['shots']==x['shots'] and v['draw']==x['draw']]
            self.assertEqual(len(pool),30)
            winner=max(pool,key=lambda r:int(r['val_correct']))
            self.assertEqual((winner['alpha'],winner['beta']),(x['alpha'],x['beta']))
            self.assertEqual(int(x['payload_bytes']),6*int(x['shots'])*(512*4+8))

    def test_predictions(self):
        for x in self.scores:
            if x['draw']!='base':
                continue
            sub=[p for p in self.pred if p['split']==x['split']]
            self.assertEqual(len(sub),int(x['n']))
            self.assertEqual(sum(p[x['model']]==p['truth'] for p in sub),int(x['correct']))

    def test_confusions(self):
        by=read(self.out/'confusion.csv')
        for x in self.scores:
            if x['draw']!='base':
                continue
            cm=[r for r in by if r['split']==x['split'] and r['model']==x['model']]
            self.assertEqual(len(cm),6)
            self.assertEqual(sum(int(r[r['truth']]) for r in cm),int(x['correct']))
            self.assertEqual(sum(int(r[c]) for c in CN[:6] for r in cm),int(x['n']))

    def test_deltas(self):
        for x in read(self.out/'paired.csv'):
            rows=[p for p in self.pred if p['split']==x['split']]
            for field,a,b in [('gain','model','reference'),('loss','reference','model')]:
                n=sum(r[x[a]]==r['truth'] and r[x[b]]!=r['truth'] for r in rows)
                self.assertEqual(n,int(x[field]))

    def test_repeat_means(self):
        for r in read(self.out/'repeat_summary.csv'):
            rows=[float(v['acc']) for v in self.scores if v['split']=='clean' and v['draw']!='base'
                  and v['shots']==r['shots'] and v['model']==r['model']]
            self.assertEqual(len(rows),5)
            self.assertAlmostEqual(float(r['mean']),np.mean(rows))
            self.assertAlmostEqual(float(r['sd']),np.std(rows,ddof=1))

    def test_stage_parity(self):
        obj=json.loads((self.out/'audit.json').read_text())
        self.assertLessEqual(max(obj['equal_logit_max'].values()),1e-5)
        self.assertEqual(obj['selected_fusion'],max(obj['fusion_trials'],key=lambda r:r['correct']))
        self.assertLess(max(float(r['merge_max']) for r in self.scores if r['merge_max']),1e-4)

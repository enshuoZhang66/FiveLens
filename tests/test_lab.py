"""Run python -m unittest discover -s tests -v. No network required."""
from pathlib import Path
import unittest,torch,os,json
from lab.core import load,K,norm
from lab.adapt import LoRA,cache_logits
from lab.distill import Pocket,soft_loss,geometry_loss,geometry_weights
from lab.reject import roc,cutoff
from lab.robust import perturb
from lab.routing import threshold
from predict import Engine

torch.set_num_threads(4)
class Algorithms(unittest.TestCase):
    def test_merge(self):
        x=torch.randn(13,17);w=torch.randn(17,7)
        m=LoRA(w,3,11)
        torch.testing.assert_close(m(x),norm(x@w))
        torch.nn.init.normal_(m.B)
        torch.testing.assert_close(m(x),norm(x@m.merged()))
    def test_cache(self):
        k=torch.eye(K)
        self.assertTrue(torch.equal(cache_logits(k,k,torch.arange(K),3).argmax(1),torch.arange(K)))
    def test_soft_loss(self):
        z=norm(torch.randn(8,5))
        self.assertLess(abs(soft_loss(z,z,3.).item()),1e-5)
        self.assertAlmostEqual(sum(geometry_loss(z,z)).item(),0.,places=5)
    def test_geometry_weights(self):
        self.assertEqual(geometry_weights({}),(3.,2.))
        self.assertEqual(geometry_weights({'kd_cosine_weight':0,'kd_relation_weight':2}),(0.,2.))
        self.assertEqual(geometry_weights({'kd_cosine_weight':0,'kd_relation_weight':0}),(0.,0.))
        for bad in (-1,True,'2'):
            with self.assertRaises(ValueError):
                geometry_weights({'kd_cosine_weight':bad})
    def test_pixel_budget(self):
        net=Pocket(norm(torch.randn(K,32))).eval()
        x=torch.rand(10,3,32,32);y=torch.arange(10)%K
        for e in (0,4/255):
            v=perturb(net,x,y,e,3)
            self.assertTrue((v-x).abs().max()<=e+1e-6 and 0<=v.min() and v.max()<=1)
    def test_roc_ties(self):
        p=torch.ones(6);q=torch.zeros(7)
        self.assertEqual(roc(p,q)['auroc'],1)
        self.assertEqual(roc(q,p)['auroc'],0)
        self.assertEqual(roc(q,q)['auroc'],.5)
        self.assertEqual(roc(p,q)['fpr95'],0)
    def test_policy(self):
        v=torch.arange(1,101)/100
        self.assertEqual((v>=cutoff(v,.95)).sum(),95)
        self.assertEqual((v>=threshold(v,.25)).sum(),25)
        self.assertEqual((v>=threshold(v,0)).sum(),0)

class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=Path(os.environ.get('FIVELENS_RUN','runs/classroom'))
        cls.assets=Path(os.environ.get('FIVELENS_ASSETS','assets'))
        cls.d=load(cls.out/'features.pt')
    def test_disjoint(self):
        d=self.d;sp=d['split']
        self.assertEqual(len(d['rows'].unique()),len(d['x']))
        self.assertTrue(torch.all(d['y'][sp['pool']]==-1))
        for k in ('support','val','cal','pool'):self.assertTrue((d['rows'][sp[k]]<50000).all())
        for k in ('test','ood'):self.assertTrue((d['rows'][sp[k]]>=50000).all())
        self.assertTrue((d['y'][sp['ood']]>=K).all() and (d['y'][sp['test']]<K).all())
    def test_features(self):
        d=self.d
        torch.testing.assert_close(norm(d['z']@d['w']),d['f'],atol=1e-5,rtol=1e-4)
    def test_models_roundtrip(self):
        saved=load(self.out/'robust.pt')
        ids=self.d['split']['test'][:8]
        for n in ['KD','AT']:
            m=Engine(self.out,self.assets,n)
            logits=m.net(self.d['x'][ids].float()/255)[0]
            torch.testing.assert_close(logits,saved[n]['logits'][ids],atol=.0001,rtol=.0001)
            self.assertIn(m.predict(self.d['x'][ids[:1]])['decision'],['拒识，建议复核','飞机','汽车','鸟','猫','狗','卡车'])
    def test_teacher(self):
        if not (self.assets/'ViT-B-32.pt').exists():self.skipTest('Full weight check needs assets')
        ix=self.d['split']['test'][:4]
        eng=Engine(self.out,self.assets)
        logits,_=eng.teacher(self.d['x'][ix])
        torch.testing.assert_close(logits,load(self.out/'teacher.pt')['logits']['Teacher'][ix],rtol=.0001,atol=.0001)
        self.assertEqual(eng.predict(self.d['x'][ix[:1]],fraction=0)['route'],'Teacher')
    def test_final(self):
        j=json.loads((self.out/'results.json').read_text(encoding='utf8'))
        for m in j['models'].values():
            self.assertEqual(sum(map(sum,m['matrix'])),len(self.d['split']['test']))
        for row in j['stress']:
            self.assertAlmostEqual(row['coverage'],row['correct_accepted']+row['wrong_accepted'],places=5)
        for rows in j['attacks'].values():
            for k,v in rows.items():
                self.assertLessEqual(v['linf'],int(''.join(x for x in k if x.isdigit()))/255+1e-6)

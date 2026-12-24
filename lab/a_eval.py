"""Evaluate already selected A checkpoints. No training or eval-time parameter search."""
from pathlib import Path
import argparse
import csv
import json
import platform
import shutil

import numpy as np
import torch

from .a_bank import CONFIG, SOURCE, base_data, digest
from .a_fit import net_for, subset
from .adapt import cache_logits
from .core import CN, K, load, jsonout, norm
from .metrics import metrics
from .report import output_csv


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pair(x,ref,y,cfg):
    a,b = x==y,ref==y
    gain,loss = int((a&~b).sum()),int((b&~a).sum())
    n=len(y)
    rng=np.random.default_rng(cfg['bootstrap_seed'])
    draws=rng.multinomial(n,np.array([gain,loss,n-gain-loss])/n,size=cfg['bootstrap'])
    lo,hi=np.quantile((draws[:,0]-draws[:,1])/n,[.025,.975])
    return dict(gain=gain,loss=loss,delta=(gain-loss)/n,lo=float(lo),hi=float(hi))


def predict(models,b,d,cfg):
    w=d['texts'][0].T*d['scale']
    out={'Zero':b['f']@w}
    errors={}
    for name,m in models.items():
        if name=='Tip':
            cache=cache_logits(b['f'],m['keys'],m['labels'],m['beta'])
            out[name]=out['Zero']+m['alpha']*cache
        else:
            net=net_for(name,d,cfg)
            net.load_state_dict(m['state'])
            net.eval()
            z=net(b['z'] if name.startswith('R') else b['f'])
            out[name]=z@w
            if name.startswith('R'):
                diff=float((z-norm(b['z']@net.merged())).abs().max())
                if not diff<1e-4:
                    raise ValueError('Invalid LoRA merge')
                errors[name]=diff
    return out,errors


def aggregate(rows):
    repeats=[r for r in rows if r['draw']!='base' and r['split']=='clean']
    ans=[]
    for n in sorted({r['shots'] for r in repeats}):
        sub=[r for r in repeats if r['shots']==n]
        ref={r['draw']:r['correct'] for r in sub if r['model']=='R8'}
        for name in sorted({r['model'] for r in sub}):
            chosen=[r for r in sub if r['model']==name]
            vals=[r['acc'] for r in chosen]
            diffs=[r['correct']-ref[r['draw']] for r in chosen]
            ans.append(dict(shots=n,model=name,mean=np.mean(vals),sd=np.std(vals,ddof=1),
                            wins_r8=sum(x>0 for x in diffs),ties_r8=diffs.count(0),
                            losses_r8=sum(x<0 for x in diffs)))
    return ans


def confirm_delivery(d,models,folder,cfg):
    # Cross-check against the unchanged official A stage, not just this analysis.
    if digest(folder/'features.pt')!=cfg['feature_sha256']:
        raise ValueError('Mismatched feature bank')
    official=load(folder/'adapt.pt')
    full,_=predict(models,d,d,cfg)
    errors={}
    for ours,theirs in [('R8','LoRA'),('H10','Adapter'),('Tip','Tip')]:
        target=official[theirs]
        torch.testing.assert_close(full[ours],target['logits'],rtol=1e-5,atol=1e-5)
        errors[ours]=float((full[ours]-target['logits']).abs().max())
        if ours!='Tip':
            assert models[ours]['step']==target['step']
        else:
            assert models[ours]['payload_bytes']==target['cache_bytes']
    return errors


@torch.no_grad()
def evaluate(bank,fits,equal,lead,out):
    torch.set_num_threads(4)
    cfg,d=base_data()
    lock=json.loads((fits/'lock.json').read_text())
    ready=json.loads((bank/'ready.json').read_text())
    if lock['config']!=digest(CONFIG) or lock['pool']!=digest(bank/'pool.pt') or ready['cfg']!=digest(CONFIG):
        raise ValueError('Changed experimental protocol or bank')
    datasets={'public':subset(d,d['split']['test'])}
    for name in ('clean','gray','blur','dim'):
        obj=load(bank/(name+'.pt'))
        if torch.isin(obj['rows'],d['rows']).any() or torch.bincount(obj['y']).tolist()!=[cfg['extra_per_class']]*K:
            raise ValueError('Invalid test set')
        if name!='clean':
            for key in ('y','rows'):
                torch.testing.assert_close(obj[key],datasets['clean'][key])
        datasets[name]=obj
    t=load(lead/'prompt.pt')
    assert digest(lead/'features.pt')==cfg['feature_sha256'] and t['step']==17
    out.mkdir(parents=True,exist_ok=False)
    summary,rows,pairs,by_class,errors,history=[],[],[],[],[],[]
    baseline=read(SOURCE/'sweep.csv')
    for info in lock['models']:
        path=fits/info['file']
        if info['sha256']!=digest(path):
            raise ValueError('Checkpoint changed')
        models=load(path)
        group=dict(draw=info['draw'],shots=info['shots'])
        main=info['draw']=='base'
        if main:
            official_errors=confirm_delivery(d,models,equal,cfg)
            # Same rule as lab.ensemble: pick branches and weight on validation only.
            idx=d['split']['val']
            va=subset(d,idx)
            val,_=predict(models,va,d,cfg)
            val['CoOp17']=d['scale']*va['f']@t['weights']['CoOp'].T
            def hits(logits):
                return int((logits.argmax(1)==va['y']).sum())
            visual=max(['H10','R8','Tip'],key=lambda k:hits(val[k]))
            trials=[dict(visual=visual,coop_weight=w,correct=hits(w*val['CoOp17']+(1-w)*val[visual]))
                    for w in (.5,.25,.75)]
            winner=max(trials,key=lambda x:x['correct'])
        for name,b in datasets.items():
            if not main and name not in ('clean','public'):
                continue
            logits,merge=predict(models,b,d,cfg)
            y=b['y']
            if main:
                logits['CoOp17']=d['scale']*b['f']@t['weights']['CoOp'].T
                w=winner['coop_weight']
                logits['Fusion']=w*logits['CoOp17']+(1-w)*logits[visual]
            preds={k:v.argmax(1) for k,v in logits.items()}
            for key,value in logits.items():
                m=metrics(value,y)
                hit=int((preds[key]==y).sum())
                summary.append(dict(**group,split=name,model=key,n=len(y),correct=hit,
                                    acc=hit/len(y),macro_f1=m['f1'],ece=m['ece'],merge_max=merge.get(key,'')))
                if main:
                    for i,cm in enumerate(m['matrix']):
                        by_class.append(dict(split=name,model=key,truth=CN[i],**dict(zip(CN,cm))))
            if main:
                for k,ref in [('H10','R8'),('H10_lr1','R8'),('Tip','H10'),('Tip','R8'),
                              ('H10','Zero'),('R8','Zero'),('Tip','Zero'),('Fusion','CoOp17')]:
                    pairs.append(dict(split=name,model=k,reference=ref,**pair(preds[k],preds[ref],y,cfg)))
                for j,num in enumerate(b['rows'].tolist()):
                    item=dict(split=name,test_id=num-50000,truth=CN[y[j]],
                              **{k:CN[p[j]] for k,p in preds.items()})
                    rows.append(item)
                    if preds['Zero'][j]==y[j] and any(preds[k][j]!=y[j] for k in ['H10','R8','Tip']):
                        errors.append(item)
            elif name=='public':
                for old in baseline:
                    if old['seed']==info['draw'] and int(old['shots'])==info['shots'] and old['model'] in ('Adapter','LoRA','Tip'):
                        key={'Adapter':'H10','LoRA':'R8','Tip':'Tip'}[old['model']]
                        history.append(dict(**group,method=key,old_model=old['model'],
                            old_correct=round(float(old['accuracy'])*len(y)),new_correct=int((preds[key]==y).sum())))
    for f in ['validation','tip_grid','selection','support','lock']:
        ext='.json' if f=='lock' else '.csv'
        shutil.copyfile(fits/(f+ext),out/(f+ext))
    for f in ('config.json','manifest.json'):
        shutil.copyfile(equal/f,out/('equal_'+f))
    for f,table in [('scores',summary),('paired',pairs),('predictions',rows),('regressions',errors),
                    ('confusion',by_class),('repeat_summary',aggregate(summary)),('sweep_bridge',history)]:
        output_csv(out/(f+'.csv'),table)
    jsonout(dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                 threads=4,device='cpu',bank_seconds=ready['seconds'],equal_logit_max=official_errors,
                 lead_step=t['step'],lead_file_sha256=digest(lead/'prompt.pt'),fusion_trials=trials,
                 selected_fusion=winner,bank_hashes={k:digest(bank/(k+'.pt')) for k in datasets if k!='public'},
                 split_sizes={k:len(v['y']) for k,v in datasets.items()}),out/'audit.json')
    print(len(summary),'evaluations',len(rows),'predictions',winner)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg,default in [('bank','runs/a_bank'),('fits','runs/a_fits'),('equal','runs/a_equal'),
                        ('lead','runs/lead32'),('out','runs/a_results')]:
        p.add_argument('--'+arg,type=Path,default=Path(default))
    evaluate(**vars(p.parse_args()))

"""Fit only on the support set, select only on validation. No evaluation data here."""
from pathlib import Path
import argparse
import copy
import time
import torch
import numpy as np
from torch.nn.functional import cross_entropy
from .a_bank import base_data, digest, CONFIG
from .adapt import Adapter, LoRA, cache_logits
from .core import seed, load, save, count, K, jsonout
from .report import output_csv


def subset(bank, ix):
    return {k: bank[k][ix] for k in ('f','z','rows','y')}


def net_for(name, d, cfg):
    if name.startswith('H'):
        return Adapter(512, int(name[1:].split('_')[0]), cfg['blend'])
    return LoRA(d['w'], int(name[1:]), int(name[1:])*cfg['alpha_over_rank'])


def train_one(name, lr, tr, va, d, cfg, log):
    seed(cfg['init_seed'])
    net = net_for(name, d, cfg)
    head = d['texts'][0].T*d['scale']
    key = 'f' if name.startswith('H') else 'z'
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    best = -1
    for step in range(1,cfg['steps']+1):
        loss = cross_entropy(net(tr[key])@head, tr['y'])
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            hits = int(((net(va[key])@head).argmax(1)==va['y']).sum())
            log.append(dict(model=name,step=step,train_loss=loss.item(),val_correct=hits))
            if hits>best:
                state = copy.deepcopy(net.state_dict())
                best,chosen = hits,step
    return dict(state=state,step=chosen,val_correct=best,lr=lr,params=count(net),
                payload_bytes=sum(x.numel()*x.element_size() for x in state.values()))


def tip_grid(tr,va,d,cfg,log):
    zero = va['f']@(d['texts'][0].T*d['scale'])
    for beta in cfg['tip_betas']:
        cache = cache_logits(va['f'],tr['f'],tr['y'],beta)
        for alpha in cfg['tip_alphas']:
            hits = int(((zero+alpha*cache).argmax(1)==va['y']).sum())
            log.append(dict(alpha=alpha,beta=beta,val_correct=hits))
    winner = max(log,key=lambda x:x['val_correct'])
    return dict(**winner,params=0,keys=tr['f'],labels=tr['y'],
                payload_bytes=sum(tr[k].numel()*tr[k].element_size() for k in ['f','y']))


def designs(cfg,d,pool):
    yield 'base',16,subset(d,d['split']['support'])
    for s in cfg['draws']:
        rng = np.random.default_rng(s)
        order = np.stack([64*i+rng.permutation(64) for i in range(K)])
        for n in cfg['shots']:
            yield str(s),n,subset(pool,order[:,:n].reshape(-1))


def fit(bank,out):
    torch.set_num_threads(4)
    start = time.perf_counter()
    cfg,d = base_data()
    pool = load(bank/'pool.pt')
    out.mkdir(parents=True,exist_ok=False)
    va = subset(d,d['split']['val'])
    blocked = torch.cat([d['rows'][v] for k,v in d['split'].items() if k!='support'])
    configs = [('H'+str(h),cfg['adapter_lr']) for h in cfg['widths']]
    configs += [('R'+str(r),cfg['lora_lr']) for r in cfg['ranks']]
    configs.append(('H10_lr1',cfg['controlled_lr']))
    curves,tip,summary,rows,locks = [],[],[],[],[]
    for draw,shots,tr in designs(cfg,d,pool):
        if torch.isin(tr['rows'],blocked).any() or len(tr['rows'].unique())!=K*shots:
            raise ValueError('Support overlaps evaluation or is duplicated')
        assert torch.bincount(tr['y']).tolist()==[shots]*K
        group = dict(draw=draw,shots=shots)
        rows.extend(dict(**group,row=int(i),label=int(y)) for i,y in zip(tr['rows'],tr['y']))
        history,grid = [],[]
        models = {name:train_one(name,lr,tr,va,d,cfg,history) for name,lr in configs}
        models['Tip'] = tip_grid(tr,va,d,cfg,grid)
        curves.extend(dict(**group,**x) for x in history)
        tip.extend(dict(**group,**x) for x in grid)
        selected = {}
        for kind in ('H','R'):
            names = [k for k in models if k.startswith(kind) and '_' not in k]
            selected[kind] = min(names,key=lambda k:(-models[k]['val_correct'],models[k]['params']))
        for name,m in models.items():
            summary.append(dict(**group,model=name,step=m.get('step',''),lr=m.get('lr',''),
                                params=m['params'],payload_bytes=m['payload_bytes'],
                                val_correct=m['val_correct'],alpha=m.get('alpha',''),beta=m.get('beta',''),
                                selected=int(name in selected.values() or name=='Tip')))
        path = out/f'models_{draw}_{shots}.pt'
        save(models,path)
        locks.append(dict(**group,chosen=selected,file=path.name,sha256=digest(path)))
        print(draw,shots,selected,round(time.perf_counter()-start,2),flush=True)
    for name,table in [('validation',curves),('tip_grid',tip),('selection',summary),('support',rows)]:
        output_csv(out/(name+'.csv'),table)
    jsonout(dict(config=digest(CONFIG),pool=digest(bank/'pool.pt'),models=locks,
                 seconds=time.perf_counter()-start),out/'lock.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bank',type=Path,default=Path('runs/a_bank'))
    p.add_argument('--out',type=Path,default=Path('runs/a_fits'))
    args=p.parse_args()
    fit(args.bank,args.out)

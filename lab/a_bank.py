"""Extra A data. Run from the project root with python -m lab.a_bank."""
import argparse
from pathlib import Path
import hashlib
import json
import time

import torch
from torch.nn import functional as F

from . import data
from .core import K, load, save, norm

CONFIG = Path('experiments/A/config.json')
SOURCE = Path('runs/classroom')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_data():
    cfg = json.loads(CONFIG.read_text())
    if digest(SOURCE/'features.pt') != cfg['feature_sha256']:
        raise ValueError('A requires the unmodified classroom feature bank')
    return cfg, load(SOURCE/'features.pt')


def conditions(x):
    rgb = x.float()/255
    gray = (rgb*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1, keepdim=True)
    return {'clean': x, 'gray': gray.expand_as(rgb)*255,
            'blur': F.avg_pool2d(F.pad(rgb,(2,2,2,2),mode='reflect'),5,stride=1)*255,
            'dim': rgb*.4*255}


@torch.no_grad()
def build(assets, dest):
    start = time.perf_counter()
    torch.set_num_threads(4)
    cfg, d = base_data()
    source = json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))['config']
    skip, n = cfg['skip_per_class'], cfg['extra_per_class']
    full = data.sample(assets, dict(source, shots=64, test=skip+n))
    tr = full['split']['support']
    ids = full['split']['test'].view(K, -1)
    extra = ids[:,skip:].reshape(-1)
    for key in ('val','pool','cal'):
        torch.testing.assert_close(full['rows'][full['split'][key]], d['rows'][d['split'][key]])
    torch.testing.assert_close(full['rows'][ids[:,:48].reshape(-1)],d['rows'][d['split']['test']])
    if torch.isin(full['rows'][extra],d['rows']).any() or len(extra.unique())!=K*n:
        raise ValueError('Unexpected overlap')
    visual = data.backbone(assets,'cpu').visual

    def encode(images):
        parts = []
        hook = visual.ln_post.register_forward_hook(lambda m,i,v: parts.append(v.cpu()))
        try:
            for batch in images.split(source['batch']):
                visual(data.pixels(batch))
        finally:
            hook.remove()
        z = torch.cat(parts)
        return dict(z=z, f=norm(z@d['w']))

    pool = dict(rows=full['rows'][tr], y=full['y'][tr], **encode(full['x'][tr]))
    for k in ('rows','y','z','f'):
        original = pool[k].view(K,64,-1)[:,:16]
        torch.testing.assert_close(original,d[k][d['split']['support']].reshape_as(original),
                                   atol=1e-5,rtol=1e-4)
    dest.mkdir(parents=True,exist_ok=False)
    save(pool,dest/'pool.pt')
    for name, images in conditions(full['x'][extra]).items():
        bank = dict(rows=full['rows'][extra], y=full['y'][extra], **encode(images))
        save(bank,dest/(name+'.pt'))
        print(name,len(extra),round(time.perf_counter()-start,2),flush=True)
    (dest/'ready.json').write_text(json.dumps({'cfg': digest(CONFIG),'seconds':time.perf_counter()-start}))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets',type=Path,default=Path('assets'))
    parser.add_argument('--out',type=Path,default=Path('runs/a_bank'))
    args = parser.parse_args()
    build(args.assets,args.out)

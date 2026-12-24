"""Shared CLIP image features for the leader's validation-locked comparisons."""
import time

import torch

from lab import data
from lab.core import K, norm, save, sync
from shift import conditions


def partition(base, full):
    """Reconstruct the original split, then exclude its test rows from the new set."""
    for name, ix in base['split'].items():
        other = full['split'][name]
        if name in ('test', 'ood'):
            other = other.view(-1, 1000)[:, :len(ix) // (K if name == 'test' else 4)].reshape(-1)
        elif name == 'support':
            other = other.view(K, 64)[:, :len(ix) // K].reshape(-1)
        for key in ('rows', 'x', 'y'):
            torch.testing.assert_close(full[key][other], base[key][ix], rtol=0, atol=0)
    known = full['split']['test']
    extra = known[~torch.isin(full['rows'][known], base['rows'])]
    if not torch.equal(torch.bincount(full['y'][extra]), torch.full((K,), 952)):
        raise ValueError('Expected exactly 952 new test images per known class')
    return extra


@torch.no_grad()
def build_bank(base, config, assets, device, dest):
    start = time.perf_counter()
    # Match the FP32 classroom bank, including the patch embedding convolution.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    full = data.sample(assets, dict(config, shots=64, test=1000))
    extra = partition(base, full)
    support = full['split']['support']
    visual = data.backbone(assets, device).visual
    batch = config['batch']

    def encode(images):
        return torch.cat([norm(visual(data.pixels(b.to(device) * 255))).cpu()
                          for b in images.split(batch)])

    # Reuse original CPU features wherever a support image was already in the bank.
    pool_f = encode(full['x'][support].float() / 255)
    original = pool_f.view(K, 64, -1)[:, :config['shots']]
    reference = base['f'][base['split']['support']].view_as(original)
    error = (original - reference).abs().max().item()
    if not error < 1e-4:
        raise ValueError(f'Inconsistent CLIP features: {error}')
    original.copy_(reference)
    pool = dict(rows=full['rows'][support], y=full['y'][support], f=pool_f)
    save(pool, dest / 'pool64.pt')
    for name, d, ids in [('classroom', base, base['split']['test']), ('holdout', full, extra)]:
        x = d['x'][ids]
        features = {}
        for key, images in conditions(x.float() / 255).items():
            print('Encoding', name, key, len(ids), flush=True)
            if key == 'clean' and name == 'classroom':
                features[key] = base['f'][ids]
            else:
                features[key] = encode(images)
            sync(device)
            print('Elapsed', round(time.perf_counter() - start, 1), 's', flush=True)
        save(dict(rows=d['rows'][ids], y=d['y'][ids], x=x, features=features),
             dest / (name + '.pt'))
    return dict(device=device, tf32=False, batch=batch, max_abs_diff=error,
                seconds=round(time.perf_counter() - start, 3),
                hardware=torch.cuda.get_device_name() if device == 'cuda' else 'CPU',
                n_classroom=len(base['split']['test']), n_holdout=len(extra))

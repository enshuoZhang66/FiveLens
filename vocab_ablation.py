from pathlib import Path
import csv, random, torch
from lab.data import backbone, tokens, TEMPLATES, NEG
from lab.core import norm
from lab.reject import scores, cutoff, roc
near = 'motorcycle bus train tractor van scooter skateboard elephant tiger lion bear wolf fox rabbit lizard turtle'.split()
far = 'chair piano castle apple table book lamp clock bottle cup spoon bowl sofa bed door window'.split()
more = 'guitar violin drum trumpet camera phone keyboard television bicycle handbag umbrella suitcase hat shoe shirt coat bridge tower forest desert beach cloud rain snow volcano island garden waterfall fish insect spider butterfly'.split()
pool = near + far + more
assert len(pool) == 64 and len(set(pool)) == 64
root = Path('runs/d95'); out = Path('runs/extension')
d = torch.load(root/'features.pt', map_location='cpu', weights_only=False)
t = torch.load(root/'teacher.pt', map_location='cpu', weights_only=False)
test, ood, cal = [d['split'][k] for k in ('test','ood','cal')]
torch.set_num_threads(4)
net = backbone(Path('assets'),'cpu')
with torch.no_grad(): emb = norm(net.encode_text(tokens([TEMPLATES[0].format(x) for x in pool],'cpu'))).cpu()
with torch.no_grad(): ref = norm(net.encode_text(tokens([TEMPLATES[0].format(x) for x in NEG],'cpu'))).cpu()
print('baseline embedding max delta:', (ref-d['neg']).abs().max().item(), flush=True)
assert torch.allclose(ref,d['neg'],atol=1e-4,rtol=1e-4)
groups = [(str(seed), n, random.Random(seed).sample(range(64),64)[:n]) for seed in range(3) for n in (8,16,32,64)]
groups += [('near',16,list(range(16))), ('far',16,list(range(16,32)))]
def measure(tag,n,ix): s=scores(t['features'],t['anchors'],emb[ix],t['logits']['Teacher'])['Negative']; m=roc(s[test],s[ood]); c=cutoff(s[cal],.95); return dict(group=tag,n=n,labels='|'.join(pool[i] for i in ix),auroc=m['auroc'],fpr95=m['fpr95'],threshold=c,false_accept=float((s[ood]>=c).float().mean()),coverage=float((s[test]>=c).float().mean()))
assert all(len(ix)==n and len(set(ix))==n for tag,n,ix in groups)
rows = [measure(*g) for g in groups]
with open(out/'vocab_ablation.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for row in rows: print(row['group'],row['n'],round(row['auroc'],4),round(row['fpr95'],4),round(row['false_accept'],4),round(row['coverage'],4))
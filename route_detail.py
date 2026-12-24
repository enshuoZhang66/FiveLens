from pathlib import Path
import csv
import torch
from lab.routing import threshold
root = Path('runs/d95'); out = Path('runs/extension')
out.mkdir(parents=True, exist_ok=True)
def load(path): return torch.load(path, map_location='cpu', weights_only=False)
d = load(root/'features.pt'); t = load(root/'teacher.pt'); r = load(root/'robust.pt')
test, ood, cal = [d['split'][k] for k in ('test','ood','cal')]
mixed = torch.cat([test, ood]); tp = t['logits']['Teacher'].argmax(1)
rows = []
for keep in (90,95,99):
    g = load(Path(f'runs/d{keep}/reject.pt'))
    teacher = g['Teacher']['MCM']
    accept = teacher['scores'] >= teacher['threshold']
    for name in ('KD','AT'):
        conf = g[name]['MSP']['scores']; edge = r[name]['logits'].argmax(1)
        for f in (0,.1,.25,.5,.75):
            cut = threshold(conf[cal],f); direct = conf >= cut
            ok = direct | accept; pred = torch.where(direct,edge,tp)
            n = int(direct[ood].sum()); rescued = int((direct[ood] & ~accept[ood]).sum())
            rows.append(dict(keep=keep,model=name,target=f,cut=cut,direct_unknown=n,teacher_rejects=rescued,unknown_n=len(ood),call_rate=float((~direct[mixed]).float().mean()),false_accept=float(ok[ood].float().mean()),correct_id=float(((pred[test]==d['y'][test]) & ok[test]).float().mean())))
with open(out/'route_detail.csv','w',newline='') as file:
    w=csv.DictWriter(file,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
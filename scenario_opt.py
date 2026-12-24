from pathlib import Path
import csv
import torch
from lab.routing import threshold
root = Path('runs/d95')
out = Path('runs/extension')
out.mkdir(parents=True, exist_ok=True)
def load(p): return torch.load(p, map_location='cpu', weights_only=False)
d = load(root/'features.pt')
t = load(root/'teacher.pt')
r = load(root/'robust.pt')
test, ood, cal = [d['split'][k] for k in ('test', 'ood', 'cal')]
y = d['y']
tp = t['logits']['Teacher'].argmax(1)
edge = r['AT']['logits'].argmax(1)
def halve(idx, seed):
	gen = torch.Generator().manual_seed(seed)
	a, b = [], []
	for label in y[idx].unique(sorted=True):
		group = idx[y[idx] == label]
		group = group[torch.randperm(len(group), generator=gen)]
		a.append(group[:len(group)//2]); b.append(group[len(group)//2:])
	return torch.cat(a), torch.cat(b)
si, ei = halve(test, 42)
su, eu = halve(ood, 43)
assert not set(si.tolist()) & set(ei.tolist())
assert not set(su.tolist()) & set(eu.tolist())
assert len(si)+len(ei)==len(test) and len(su)+len(eu)==len(ood)
mean = lambda x: x.float().mean().item()
def metrics(ids, unk, direct, accept, pred):
	ok = direct | accept
	fa = mean(ok[unk]); fr = mean(~ok[ids])
	wrong = mean(ok[ids] & (pred[ids] != y[ids]))
	call = .6*mean(~direct[ids]) + .4*mean(~direct[unk])
	return dict(fa=fa, fr=fr, wrong=wrong, call=call)
def cost(m, w):
	return .4*w[0]*m['fa'] + .6*w[1]*m['fr'] + .6*w[2]*m['wrong'] + w[3]*m['call']
rows = []
for keep in (90, 95, 99):
	g = load(Path(f'runs/d{keep}/reject.pt'))
	teacher = g['Teacher']['MCM']
	accept = teacher['scores'] >= teacher['threshold']
	conf = g['AT']['MSP']['scores']
	for frac in (0, .1, .25, .5, .75):
		cut = threshold(conf[cal], frac)
		direct = conf >= cut
		pred = torch.where(direct, edge, tp)
		sel = metrics(si, su, direct, accept, pred)
		eva = metrics(ei, eu, direct, accept, pred)
		rows.append(dict(keep=keep, target=frac, tcut=float(teacher['threshold']), ecut=cut, sel=sel, eva=eva))
		if keep == 95 and frac == 0:
			full = metrics(test, ood, direct, accept, pred)
			assert abs(full['fa'] - 67/192) < 1e-6
			assert abs(full['fr'] - 11/288) < 1e-6 and full['call'] == 1
assert len(rows) == 15
assert not set(cal.tolist()) & set(test.tolist())
assert not set(cal.tolist()) & set(ood.tolist())
def flat(r):
	q = {k:r[k] for k in ('keep', 'target', 'tcut', 'ecut')}
	q.update({'sel_'+k:v for k,v in r['sel'].items()})
	q.update({'eval_'+k:v for k,v in r['eva'].items()})
	return q
def save_csv(path, data):
	with path.open('w', newline='') as f:
		w = csv.DictWriter(f, fieldnames=list(data[0]))
		w.writeheader(); w.writerows(data)
save_csv(out/'scenario_candidates.csv', [flat(x) for x in rows])
scenarios = [
	('unknown_high', (10,1,1,.05), 1.0),
	('id_reject_high', (1,10,1,.05), 1.0),
	('limited_compute', (2,1,1,.5), .5)
]
winners = []
for name, w, cap in scenarios:
	feasible = [r for r in rows if r['sel']['call'] <= cap]
	assert feasible
	best = min(feasible, key=lambda r: cost(r['sel'], w))
	q = flat(best)
	q.update(scenario=name, weights=str(w), cap=cap)
	q['sel_cost'] = cost(best['sel'], w)
	q['eval_cost'] = cost(best['eva'], w)
	winners.append(q)
save_csv(out/'scenario_winners.csv', winners)
print('wrote scenario candidates and winners')

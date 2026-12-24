"""Create a self-contained experiment branch without changing the supplied run."""
import argparse,shutil,json
from pathlib import Path
from lab.core import jsonout
from run import STAGES

PARAMS={'lead':['prompt_steps'],'A':['rank','alpha','blend','bottleneck','steps'],
        'B':['temperature','epochs','kd_cosine_weight','kd_relation_weight'],
        'C':['pgd','eps','robust_epochs'],'D':['retain']}
p=argparse.ArgumentParser()
p.add_argument('role',choices=PARAMS)
p.add_argument('dest',type=Path)
p.add_argument('settings',nargs='*',help='key=JSON')
p.add_argument('--source',type=Path,default=Path('runs/classroom'))
a=p.parse_intermixed_args()
origin=a.source;dest=a.dest
m=json.loads((origin/'manifest.json').read_text(encoding='utf8'))
for setting in a.settings:
    key,val=setting.split('=',1)
    if key not in PARAMS[a.role]:p.error('Allowed: '+str(PARAMS[a.role]))
    m['config'][key]=json.loads(val)
remove={a.role}
for k,(_,f,deps) in STAGES.items():
    if remove.intersection(deps):remove.add(k)
dest.mkdir(exist_ok=False,parents=True)
for k,(_,f,_) in STAGES.items():
    if k in remove:m['done'].pop(k,None)
    elif k in m['done']:
        shutil.copyfile(origin/f,dest/f)
        if k=='B':shutil.copyfile(origin/'pocket.pt',dest/'pocket.pt')
        if k=='C':shutil.copyfile(origin/'hardened.pt',dest/'hardened.pt')
jsonout(m,dest/'manifest.json');jsonout(m['config'],dest/'config.json')
print(f'python run.py all --resume --config "{dest}/config.json" --out "{dest}"')

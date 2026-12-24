"""Build the offline viewer from CSV. No weight or image files embedded."""
import argparse
import csv
import json
from pathlib import Path


def build(folder):
    data = {}
    for name in ('scores','selection','repeat_summary','tip_grid','paired','confusion','validation','regressions'):
        with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:
            rows=[r for r in csv.DictReader(f) if r.get('draw','base')=='base']
        if name=='regressions':
            rows=[r for s in ('clean','gray','blur','dim','public') for r in [x for x in rows if x['split']==s][:12]]
        data[name]=rows
    html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    (folder.parent/'index.html').write_text(html.replace('/*DATA*/',raw),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=Path('experiments/A/results'))
    build(p.parse_args().results)

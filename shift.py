"""Independent C x leader x D experiment. Separate corrupted ID from semantic OOD."""
import argparse,torch,json
from pathlib import Path
from lab.core import load,norm
from lab.reject import cutoff,roc
from lab.report import output_csv
from lab.distill import restore,predict

@torch.no_grad()
def study(out,assets,device,students_only=False):
    torch.set_num_threads(4)
    c=json.loads((out/'manifest.json').read_text())['config']
    d=load(out/'features.pt',device)
    if not students_only:
        from lab.data import backbone,pixels,TEMPLATES
    visual=None if students_only else backbone(assets,device).visual
    ids,cal,ood=[d['split'][v] for v in ['test','cal','ood']]
    x=d['x'][ids].float()/255
    y=d['y'][ids]
    transformations={'clean':x,'gray':(x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True).expand_as(x),
                     'blur':torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x,(2,2,2,2),mode='reflect'),5,stride=1),
                     'dim':.4*x}
    texts={} if students_only else {**dict(zip(TEMPLATES,d['texts'])),'CoOp':load(out/'prompt.pt',device)['weights']['CoOp'],
           'Templates':norm(d['texts'].mean(0))}
    rows=[]
    def evaluate(name,condition,sim,clean,cal_sim,unknown):
        score=lambda v:v.softmax(1).amax(1)
        threshold=cutoff(score(cal_sim),c['retain'])
        pred=sim.argmax(1);good=pred==y;accepted=score(sim)>=threshold
        record=roc(score(sim),score(unknown))
        rows.append(dict(model=name,condition=condition,accuracy=good.float().mean().item(),
            prediction_changed=(pred!=clean.argmax(1)).float().mean().item(),
            id_reject=(~accepted).float().mean().item(),accepted_wrong=(accepted&~good).float().mean().item(),
            auroc_vs_clean_unknown=record['auroc']))
    for condition,images in transformations.items():
        print('condition',condition,flush=True)
        if not students_only:
            emb=d['f'][ids] if condition=='clean' else norm(torch.cat([visual(pixels(v*255)) for v in images.split(c['batch'])]))
            for name,text in texts.items():
                evaluate(name,condition,emb@text.T,d['f'][ids]@text.T,d['f'][cal]@text.T,d['f'][ood]@text.T)
        for n,file in [('KD','pocket.pt'),('CleanFT','cleanft.pt'),('AT','hardened.pt')]:
            if not (out/file).exists():continue
            net=restore(load(out/file,device))
            def sim(v):return predict(net,v)[1]@net.anchors.T
            evaluate(n,condition,sim(images),sim(x),sim(d['x'][cal].float()/255),sim(d['x'][ood].float()/255))
    output_csv(out/'shift.csv',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--out',type=Path,default=Path('runs/classroom'))
    p.add_argument('--device',default='cpu')
    p.add_argument('--students-only',action='store_true')
    a=p.parse_args()
    study(a.out,a.assets,a.device,a.students_only)

"""B: independent image-only students. Share initialization, labels, update budget and batches."""
import time,copy
import torch
from torch import nn
import torch.nn.functional as F
from .core import accuracy,seed,load,save,norm,count,latency

class Pocket(nn.Module):
    def __init__(self,anchors):
        super().__init__()
        self.register_buffer('anchors',anchors.detach().clone())
        def block(a,b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),
                                 nn.SiLU(),nn.MaxPool2d(2))
        self.body=nn.Sequential(block(3,24),block(24,48),block(48,80),
                nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(320,anchors.shape[-1]))
    def forward(self,x):
        z=norm(self.body((x-.48)/.25))
        return 30*z@self.anchors.T,z

def soft_loss(pred,target,temp):
    return F.kl_div((pred/temp).log_softmax(1),(target/temp).softmax(1),
        reduction='batchmean')*temp**2

def geometry_loss(x,y):
    return (1-(x*y).sum(1)).mean(),F.mse_loss(x@x.T,y@y.T)

def geometry_weights(config):
    """Weights of the cosine and relation terms in KD; defaults preserve the baseline."""
    cosine=config.get('kd_cosine_weight',3.0)
    relation=config.get('kd_relation_weight',2.0)
    if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and v>=0
               for v in (cosine,relation)):
        raise ValueError('KD geometry weights must be nonnegative numbers.')
    return float(cosine),float(relation)

def augment(x):
    b=len(x)
    x=torch.where(torch.rand(b,1,1,1,device=x.device)<.5,x.flip(-1),x)
    a,b=torch.randint(5,(2,)).tolist()
    return F.pad(x,(2,2,2,2),mode='reflect')[:,:,a:a+32,b:b+32]

@torch.no_grad()
def predict(net,x):
    net.eval()
    pred=[net(b) for b in x.split(128)]
    return tuple(torch.cat(v) for v in zip(*pred))

def fit(mode,t,d,c,device):
    seed(c['seed']+313)
    cosine_weight,relation_weight=geometry_weights(c)
    net=Pocket(t['anchors']).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,c['epochs'])
    tr,pool,val=[d['split'][k] for k in ['support','pool','val']]
    x=d['x'].float()/255
    best=-1;curve=[];start=time.perf_counter()
    for epoch in range(c['epochs']):
        net.train()
        total=[]
        for idx in pool[torch.randperm(len(pool))].split(64):
            labels=tr[torch.randint(len(tr),(24,))]
            ids=labels if mode=='CE' else torch.cat([labels,idx])
            logits,z=net(augment(x[ids]))
            loss=F.cross_entropy(logits[:len(labels)],d['y'][labels])
            target=t['logits']['Teacher'][ids]
            if mode=='Hard':
                loss=loss+F.cross_entropy(logits[24:],target[24:].argmax(1))
            if mode in ['KL','KD']:
                loss=loss+.5*soft_loss(logits,target,c['temperature'])
            if mode=='KD':
                cosine,relation=geometry_loss(z,t['features'][ids])
                loss=loss+cosine_weight*cosine+relation_weight*relation
            opt.zero_grad();loss.backward();opt.step()
            total.append(loss.detach())
        sched.step()
        score=accuracy(predict(net,x[val])[0],d['y'][val])
        curve.append([epoch+1,torch.stack(total).mean().item(),score])
        if score>best:
            state=copy.deepcopy(net.state_dict());best=score;chosen=epoch+1
    net.load_state_dict(state);net.eval()
    elapsed=time.perf_counter()-start
    logits,emb=predict(net,x)
    print(mode,'val',round(best,4),'epoch',chosen,round(elapsed,1),'s',flush=True)
    return dict(state=state,logits=logits,features=emb,history=curve,epoch=chosen,params=count(net),
                seconds=elapsed,latency=latency(lambda:net(d['x'][:1].float()/255),device,60))

def run(d,out,c,device,assets):
    t=load(out/'teacher.pt',device)
    results={}
    for mode in ['CE','Hard','KL','KD']:
        results[mode]=fit(mode,t,d,c,device)
    save(results,out/'student.pt')
    save(results['KD']['state'],out/'pocket.pt')

def restore(state):
    net=Pocket(state['anchors']).to(state['anchors'].device)
    net.load_state_dict(state)
    return net.eval()

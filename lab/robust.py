"""C: evaluate only the local students on held-out classroom images in [0,1]."""
import copy,torch,time
import torch.nn.functional as F
from .distill import restore,predict,augment,soft_loss
from .core import load,save,accuracy,seed

def perturb(net,x,y,eps,steps,random_start=True):
    # Eval mode prevents test samples from changing batch-normalization statistics.
    net.eval()
    delta=torch.empty_like(x).uniform_(-eps,eps) if random_start else torch.zeros_like(x)
    adv=(x+delta).clamp(0,1)
    step=eps if steps==1 else 2.5*eps/steps
    for _ in range(steps):
        adv=adv.detach().requires_grad_(True)
        grad=torch.autograd.grad(F.cross_entropy(net(adv)[0],y),adv)[0]
        delta=(adv.detach()+step*grad.sign()-x).clamp(-eps,eps)
        adv=(x+delta).clamp(0,1)
    return adv.detach()

def harden(net,d,c,teacher,adversarial=True):
    opt=torch.optim.AdamW(net.parameters(),lr=.0004)
    x=d['x'].float()/255
    tr,pool,val=[d['split'][k] for k in ['support','pool','val']]
    track=[];best=-1
    for ep in range(c['robust_epochs']):
        for idx in pool[torch.randperm(len(pool))].split(64):
            ids=torch.cat([tr[torch.randint(len(tr),(16,))],idx])
            clean=augment(x[ids])
            target=teacher[ids]
            labels=torch.cat([d['y'][ids[:16]],target[16:].argmax(1)])
            if adversarial:
                adv=perturb(net,clean,labels,4/255,3)
                net.train()
                raw,attacked=net(torch.cat([clean,adv]))[0].chunk(2)
                loss=F.cross_entropy(raw[:16],labels[:16])+.5*soft_loss(raw,target,c['temperature'])
                loss=loss+F.cross_entropy(attacked,labels)
            else:
                net.train()
                raw=net(clean)[0]
                loss=F.cross_entropy(raw[:16],labels[:16])+.5*soft_loss(raw,target,c['temperature'])
            opt.zero_grad();loss.backward();opt.step()
        fg=perturb(net,x[val],d['y'][val],4/255,1,False)
        clean_acc=accuracy(predict(net,x[val])[0],d['y'][val])
        adv_acc=accuracy(predict(net,fg)[0],d['y'][val])
        track.append([ep+1,clean_acc,adv_acc])
        score=clean_acc+adv_acc if adversarial else clean_acc
        if score>best:
            state=copy.deepcopy(net.state_dict());best=score
    net.load_state_dict(state)
    return track

def run(d,out,c,device,assets):
    state=load(out/'pocket.pt',device)
    teacher=load(out/'teacher.pt',device)['logits']['Teacher']
    base=restore(state)
    models=[('KD',base)]
    clean_net=None;clean_curve=None
    if c.get('clean_control',False):
        seed(c['seed']+5)  # C is the sixth stage in run.py; keep the control on the same start state
        clean_net=restore(state)
        clean_curve=harden(clean_net,d,c,teacher,adversarial=False)
        models.append(('CleanFT',clean_net))
    seed(c['seed']+5)
    net=restore(state)
    curve=harden(net,d,c,teacher)
    models.append(('AT',net))
    x=d['x'].float()/255
    test=d['split']['test']
    y=d['y'][test]
    result={}
    for name,model in models:
        seed(c['seed']+515)
        logits,features=predict(model,x)
        record=dict(logits=logits,features=features,state=model.state_dict(),attacks={})
        for eps in c['eps']:
            for method,steps in [('FGSM',1),('PGD',c['pgd'])]:
                parts=[perturb(model,x[idx],d['y'][idx],eps/255,steps,method=='PGD') for idx in test.split(64)]
                adv=torch.cat(parts)
                diff=(adv-x[test]).abs().max().item()
                assert diff<=eps/255+1e-6 and 0<=adv.min() and adv.max()<=1
                a,z=predict(model,adv)
                record['attacks'][method+str(eps)]=dict(logits=a,max_delta=diff,features=z)
                if method=='PGD' and eps==max(c['eps']):
                    record['example']=adv.cpu()
        result[name]=record
        print(name,'clean',accuracy(logits[test],y),'PGD',accuracy(a,y),flush=True)
    result['history']=curve
    if c.get('clean_control',False):
        result['clean_history']=clean_curve
        save(clean_net.state_dict(),out/'cleanft.pt')
    save(result,out/'robust.pt')
    save(net.state_dict(),out/'hardened.pt')

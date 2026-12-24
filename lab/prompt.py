"""Leader: natural-language ensemble and differentiable CoOp, fixed image encoder."""
import torch,time
from torch import nn
import torch.nn.functional as F
from .core import K,NAMES,norm,accuracy,save,count
from .data import tokens,backbone,TEMPLATES

class SoftPrompt(nn.Module):
    def __init__(self,model,device):
        super().__init__()
        self.model=model
        ids=tokens([TEMPLATES[0].format(n) for n in NAMES[:K]],device)
        self.ends=ids.argmax(-1)
        # Keep class, punctuation and EOT fixed if the template prefix changes.
        prefix=TEMPLATES[0].split('{}')[0]
        n_ctx=int(tokens([prefix],device)[0].argmax())-1
        if n_ctx < 1 or not torch.equal(ids[:,1:1+n_ctx],ids[:1,1:1+n_ctx].expand(K,-1)):
            raise ValueError('Expected a shared nonempty prompt prefix')
        length=int(self.ends.max())+1
        self.emb=model.token_embedding(ids[:,:length]).detach()
        # Causal CLIP attention means positions after EOT cannot affect its representation.
        for block in model.transformer.resblocks:
            block.attn_mask=block.attn_mask[:length,:length]
        self.ctx=nn.Parameter(self.emb[0,1:1+n_ctx].clone())
    def forward(self):
        m=self.model
        x=torch.cat([self.emb[:,:1],self.ctx[None].expand(K,-1,-1),self.emb[:,1+len(self.ctx):]],dim=1)
        h=m.transformer((x+m.positional_embedding[:x.shape[1]]).transpose(0,1)).transpose(0,1)
        z=m.ln_final(h)[torch.arange(K,device=x.device),self.ends]
        return norm(z@m.text_projection)

def run(d,out,c,device,assets):
    start=time.perf_counter()
    p=SoftPrompt(backbone(assets,device),device)
    with torch.no_grad():
        init_error=(p()-d['texts'][0]).abs().max().item()
    if not (init_error<=1e-4 and count(p)==p.ctx.numel()):
        raise ValueError('Initial template mismatch or unfrozen CLIP parameters')
    expected=torch.full((p.emb.shape[1],)*2,float('-inf'),device=device).triu_(1)
    if not all(torch.equal(b.attn_mask,expected) for b in p.model.transformer.resblocks):
        raise ValueError('Truncated attention mask must remain causal')
    base=d['f']*d['scale']
    tr,val=[d['split'][k] for k in ['support','val']]
    opt=torch.optim.SGD([p.ctx],lr=.002,momentum=.9)
    history=[];best=-1
    for step in range(c['prompt_steps']+1):
        w=p()
        l=F.cross_entropy(base[tr]@w.T,d['y'][tr])
        score=accuracy(base[val]@w.detach().T,d['y'][val])
        history.append([step,l.item(),score])
        if step and score>best:
            best=score;ctx=p.ctx.detach().clone();weight=w.detach();chosen=step
        if step==c['prompt_steps']:break
        opt.zero_grad();l.backward();nn.utils.clip_grad_norm_([p.ctx],2.0);opt.step()
    heads={'Zero':d['texts'][0],'Templates':norm(d['texts'].mean(0)),'CoOp':weight}
    # Terminal weights are diagnostic only. Keep them out of the fusion candidates.
    audit=dict(shape=list(p.ctx.shape),eot=p.ends.tolist(),length=p.emb.shape[1],
               causal_blocks=len(p.model.transformer.resblocks),init_max_error=init_error,
               classes=NAMES[:K],template=TEMPLATES[0])
    save(dict(weights=heads,ctx=ctx,history=history,step=chosen,params=ctx.numel(),
              terminal=w.detach(),terminal_ctx=p.ctx.detach().clone(),audit=audit,
              seconds=time.perf_counter()-start),out/'prompt.pt')
    print('CoOp validation',best,'step',chosen)

"""Validation-only weight refinement at the original serialized-byte ceiling."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import config as C
import data as D
import model as M
import quant as Q
import jointeval as J
import fresh_paths as P
from review_interaction import probabilities

OUT=Path(C.RESULTS)/'review_refine_v2'

class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,latent,quantized):return quantized
    @staticmethod
    def backward(ctx,gradient):return gradient,None

def quant_weight(w,bits):
    level=2**(bits-1)-1
    with torch.no_grad():
        scale=(w.double().abs().amax(1,keepdim=True)/level).half().double()
        scale=torch.where(scale==0,torch.ones_like(scale),scale)
        q=(w.double()/scale).round().clamp(-level,level)
        value=(q*scale).float()
    return STE.apply(w,value)

class QuantLinear(nn.Module):
    def __init__(self,linear,bits):
        super().__init__();self.weight=nn.Parameter(linear.weight.detach().clone())
        self.bias=nn.Parameter(linear.bias.detach().clone());self.bits=bits
    def forward(self,x):
        return F.linear(x,quant_weight(self.weight,self.bits),STE.apply(self.bias,self.bias.half().float()))

def quant_train(model,bits):
    m=copy.deepcopy(model)
    layers=list(m.quant_layers())
    for (name,layer),bit in zip(layers,bits):
        q=QuantLinear(layer,bit)
        if name.startswith('blk'):
            block,fc=name.split('.');m.blocks[int(block[3:])][int(fc[-1])-1]=q
        else:setattr(m,name,q)
    with torch.no_grad():
        for p in M.anchor_params(m):p.copy_(p.half().float())
    return m

def plain_model(teacher,state):
    m=copy.deepcopy(teacher);m.load_state_dict(state);m.eval();return m

class RecalMap:
    def __init__(self,rec):
        for key in ['g','q','lev','slo','shi']:setattr(self,key,torch.tensor(getattr(rec,key),dtype=torch.float32))
    def __call__(self,z):
        G=len(self.g);pos=(.5*(1+torch.erf(z/np.sqrt(2)))-self.lev[0])/(self.lev[1]-self.lev[0])
        k=pos.floor().long().clamp(0,G-2);t=(pos-k).clamp(0,1)
        idx=k+torch.arange(z.shape[-1])*G;q=self.q.flatten()
        value=q[idx]+t*(q[idx+1]-q[idx])
        value=torch.where(z<self.g[0],self.q[:,0]+self.slo*(z-self.g[0]),value)
        return torch.where(z>self.g[-1],self.q[:,-1]+self.shi*(z-self.g[-1]),value)

def gaussian_loss(pred,target):
    mu,f,d=pred;mt,ft,dt=target;scale=ft.square().sum(-1)+dt
    return (((mu-mt).square()+(f-ft).square().sum(-1)+(d.sqrt()-dt.sqrt()).square())/scale).mean()

def samples(pred,rec,e1,e2):
    mu,f,d=pred;sd=(f.square().sum(-1)+d).sqrt()
    z=(torch.einsum('bdr,bsr->bsd',f,e1)+d.sqrt()[:,None,:]*e2)/sd[:,None,:]
    return mu[:,None,:]+sd[:,None,:]*rec(z)

def soft_events(x,ev):
    raw=x.reshape(*x.shape[:-1],C.HORIZON,ev.N)*torch.tensor(ev.std,dtype=x.dtype)+torch.tensor(ev.mean,dtype=x.dtype)
    agg=raw@torch.tensor(ev.w,dtype=x.dtype)
    width=max(float(np.sqrt(np.sum((ev.std*ev.w)**2)))*.1,1e-5)
    p=torch.sigmoid((agg[...,None,:]-torch.tensor(ev.caps,dtype=x.dtype)[:,None])/width)
    count=torch.sigmoid((raw-torch.tensor(ev.tau,dtype=x.dtype))/(torch.tensor(ev.std,dtype=x.dtype)*.1).clamp_min(1e-5)).sum(-1)
    k=torch.sigmoid((count[...,None,:]-(torch.tensor(ev.ks,dtype=x.dtype)[:,None]-.5))/.25)
    peak=torch.sigmoid((agg.max(-1).values-float(ev.caps[1]))/width)[...,None]
    return torch.cat([p.flatten(-2),k.flatten(-2),peak],-1)

def develop(a):
    start=time.time();torch.set_num_threads(1);M.set_determinism(a.seed)
    OUT.mkdir(exist_ok=True);stem=OUT/f'{a.dataset}_s{a.seed}';dest=stem.with_name(stem.name+'_selection.json')
    if dest.exists():print('Preserving',dest,flush=True);return
    ds,mean,std,ev,_=P._setup(a.dataset);sp=ds['splits'];L=M.spec(a.dataset)['lookback']
    xc,yc=D.windows(ds,sp['cal'],mean,std,L)
    mid=len(sp['sel'])//2;oa=sp['sel'][:mid][np.linspace(0,mid-1,min(1024,mid),dtype=int)]
    nb=len(sp['sel'])-mid;ob=sp['sel'][mid:][np.linspace(0,nb-1,min(256,nb),dtype=int)]
    x0,y0=D.windows(ds,oa,mean,std,L);x1,y1=D.windows(ds,ob,mean,std,L)
    checkpoint=Path(C.CACHE)/'models'/f'{a.dataset}_s{a.seed}.pt'
    teacher=M.build(a.dataset,xc.shape[1],yc.shape[1],ds['Y'].shape[1]);teacher.load_state_dict(torch.load(checkpoint,weights_only=True));teacher.eval()
    meta=json.loads((Path(C.RESULTS)/'raw'/f'{a.dataset}_s{a.seed}_sel_light.json').read_text())
    interaction=json.loads((Path(C.RESULTS)/'review_interaction'/f'{a.dataset}_s{a.seed}_selection.json').read_text())
    configs={k:meta['configs'][k] for k in ['U3','HAWQ-MSE@3','JERA-T@3']};configs['Interaction@3']=interaction['selected']['bits']
    unique={}
    for name,bits in configs.items():unique.setdefault(tuple(bits),[]).append(name)
    budget=int(meta['budgets']['3']);xt=torch.from_numpy(x0);xv=torch.from_numpy(x1)
    with torch.no_grad():t0=teacher(xt);t1=teacher(xv)
    recT=J.fit_recal(*M.predict(teacher,xc),yc);mapT=RecalMap(recT)
    fp1=M.predict(teacher,x1);tp=[probabilities(fp1,recT,y1,ev,400,s) for s in [715,716]]
    median=fp1[0]+J.marg_sd(fp1[1],fp1[2])*recT.med
    fp_mase=float((np.abs(ev.to_raw(median)-ev.to_raw(y1))/ev.scale).mean())
    rows=[];states={};histories={}
    for index,(bits,aliases) in enumerate(unique.items()):
        for event_weight in [0.,10.]:
            name=f'c{index}_event{int(event_weight)}';m=quant_train(teacher,bits)
            initial=Q.quantised_model(teacher,bits);recS=J.fit_recal(*M.predict(initial,xc),yc);mapS=RecalMap(recS)
            with torch.no_grad():
                initial_pred=m(xv);reference=initial(xv)
                for x,y in zip(initial_pred,reference):assert torch.allclose(x,y,rtol=1e-5,atol=1e-6)
                best=float(gaussian_loss(initial_pred,t1))
            state=copy.deepcopy(m.state_dict());best_step=0;history=[dict(step=0,loss=best)]
            opt=torch.optim.Adam(m.parameters(),lr=1e-4)
            g_data=torch.Generator().manual_seed(91300+a.seed)
            g_event=torch.Generator().manual_seed(92300+a.seed)
            for step in range(1,301):
                ix=torch.randint(len(xt),(64,),generator=g_data);pred=m(xt[ix]);target=tuple(z[ix] for z in t0)
                loss=gaussian_loss(pred,target)
                if event_weight:
                    diffs=[]
                    for ensemble in range(2):
                        e1=torch.randn(64,32,m.r,generator=g_event);e2=torch.randn(64,32,m.d,generator=g_event)
                        ps=soft_events(samples(pred,mapS,e1,e2),ev).mean(1)
                        with torch.no_grad():pt=soft_events(samples(target,mapT,e1,e2),ev).mean(1)
                        diffs.append(ps-pt)
                    loss=loss+event_weight*(diffs[0]*diffs[1]).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                with torch.no_grad():
                    for p in M.anchor_params(m):p.copy_(p.half().float())
                if step%50==0:
                    with torch.no_grad():score=float(gaussian_loss(m(xv),t1))
                    history.append(dict(step=step,loss=score))
                    if score<best:best=score;state=copy.deepcopy(m.state_dict());best_step=step
            plain=plain_model(teacher,state);size=Q.verify_roundtrip(plain,bits);assert size<=budget
            qm=Q.quantised_model(plain,bits)
            m.load_state_dict(state)
            with torch.no_grad():
                for lhs,rhs in zip(m(xv),qm(xv)):assert torch.allclose(lhs,rhs,rtol=1e-5,atol=1e-6)
            rec=J.fit_recal(*M.predict(qm,xc),yc);pred=M.predict(qm,x1)
            ps=[probabilities(pred,rec,y1,ev,400,s) for s in [715,716]]
            error=float(((ps[0]-tp[0])*(ps[1]-tp[1])).mean())
            median=pred[0]+J.marg_sd(pred[1],pred[2])*rec.med
            mase=float((np.abs(ev.to_raw(median)-ev.to_raw(y1))/ev.scale).mean())
            row=dict(name=name,aliases=aliases,bits=list(bits),event_weight=event_weight,selected_step=best_step,
                gaussian_loss=best,teacher_error=error,mase=mase,dmase_pct=100*(mase/fp_mase-1),bytes=size)
            rows.append(row);states[name]=state;histories[name]=history
            blob=Q.pack_model(plain,bits);path=stem.with_name(stem.name+'_'+name+'.bin');path.write_bytes(blob)
            row['blob_sha256']=hashlib.sha256(blob).hexdigest();row['blob_file']=path.name
            print(a.dataset,a.seed,name,row,'seconds',round(time.time()-start,1),flush=True)
    feasible=[r for r in rows if r['dmase_pct']<=2.]
    chosen=min(feasible or rows,key=lambda r:(r['teacher_error'],r['name']))
    statefile=stem.with_name(stem.name+'_states.pt');torch.save(states,statefile)
    record=dict(dataset=a.dataset,seed=a.seed,budget=budget,selected=chosen,candidates=rows,
        feasible_point_accuracy=bool(feasible),histories=histories,seconds=time.time()-start,
        development_origins=oa.tolist(),validation_origins=ob.tolist(),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        states_sha256=hashlib.sha256(statefile.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        status='Validation-only development; no test arrays constructed; no claimed test success')
    dest.write_text(json.dumps(record,indent=2)+'\n');dest.with_suffix('.sha256').write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('seed',type=int);develop(p.parse_args())

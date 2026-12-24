"""Blended teacher/observed event targets with exact endpoint replay controls."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:
 os.environ.setdefault(key,'1')
import argparse,copy,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import config as C
import data as D
import model as M
import quant as Q
import jointeval as J
import fresh_paths as P
from review_interaction import probabilities
from review_refine import quant_train,plain_model,RecalMap,gaussian_loss,samples,soft_events

OUT=Path(C.RESULTS)/'review_mixed_refine'
PRIOR=Path(C.RESULTS)/'review_observed_refine'
MIXES={'TeacherEvent':0.,'ObservedEvent':1.,'Mix25':.25,'Mix50':.5,'Mix75':.75}
from review_mixed_loss import blended_target
ARMS=['Generic','TeacherEvent','ObservedEvent','Mix25','Mix50','Mix75']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def choose(rows):
 feasible=[r for r in rows if r['dmase_pct']<=2.]
 return min(feasible or rows,key=lambda r:(r['observed_brier'],r.get('step',0),r.get('name',''))),bool(feasible)

def origins(sp):
 sel=sp['sel'];q=len(sel)//4;mid=len(sel)//2
 roles={'map':sel[:q-C.HORIZON],'train':sel[q:mid-C.HORIZON],'validation':sel[mid:]}
 for key,cap in [('map',512),('train',1024),('validation',256)]:
  a=roles[key];assert len(a)>30;roles[key]=a[np.linspace(0,len(a)-1,min(cap,len(a)),dtype=int)]
 for left,right in [('map','train'),('train','validation')]:assert roles[left].max()+C.HORIZON<roles[right].min()+1
 for a in roles.values():assert not np.intersect1d(a,np.concatenate([sp['cal'],sp['test']])).size
 return roles

def develop(a):
 start=time.time();torch.set_num_threads(1);M.set_determinism(a.seed)
 OUT.mkdir(exist_ok=True);stem=OUT/f'{a.dataset}_s{a.seed}';dest=stem.with_name(stem.name+'_selection.json')
 preflight=OUT/'preflight.json';pre=json.loads(preflight.read_text());assert pre['passed']
 for name,h in pre['sources'].items():assert sha(name)==h
 prior_path=PRIOR/dest.name;prior=json.loads(prior_path.read_text());assert sha(prior_path)==prior_path.with_suffix('.sha256').read_text().strip()
 if dest.exists():
  assert sha(dest)==dest.with_suffix('.sha256').read_text().strip();print('Preserving',dest,flush=True);return
 ds,mean,std,ev,_=P._setup(a.dataset);sp=ds['splits'];role=origins(sp);L=M.spec(a.dataset)['lookback']
 accessed=[]
 def windows(key):
  oo=role[key];accessed.append(dict(role=key,origins=oo.tolist()))
  return D.windows(ds,oo,mean,std,L)
 xm,ym=windows('map');x0,y0=windows('train');x1,y1=windows('validation')
 checkpoint=Path(C.CACHE)/'models'/f'{a.dataset}_s{a.seed}.pt'
 teacher=M.build(a.dataset,xm.shape[1],ym.shape[1],ds['Y'].shape[1]);teacher.load_state_dict(torch.load(checkpoint,weights_only=True));teacher.eval()
 meta_path=Path(C.RESULTS)/'raw'/f'{a.dataset}_s{a.seed}_sel_light.json'
 interaction_path=Path(C.RESULTS)/'review_interaction'/f'{a.dataset}_s{a.seed}_selection.json'
 meta=json.loads(meta_path.read_text());interaction=json.loads(interaction_path.read_text())
 assert sha(interaction_path)==interaction_path.with_suffix('.sha256').read_text().strip()
 configs={k:meta['configs'][k] for k in ['U3','HAWQ-MSE@3','JERA-T@3']};configs['Interaction@3']=interaction['selected']['bits']
 unique={}
 for name,bits in configs.items():unique.setdefault(tuple(bits),[]).append(name)
 budget=int(meta['budgets']['3']);xt=torch.from_numpy(x0);xv=torch.from_numpy(x1)
 with torch.no_grad():t0=teacher(xt)
 recT=J.fit_recal(*M.predict(teacher,xm),ym);mapT=RecalMap(recT)
 fp1=M.predict(teacher,x1);tp=[probabilities(fp1,recT,y1,ev,400,s) for s in [715,716]]
 median=fp1[0]+J.marg_sd(fp1[1],fp1[2])*recT.med
 fp_mase=float((np.abs(ev.to_raw(median)-ev.to_raw(y1))/ev.scale).mean())
 obs_train=torch.tensor(ev.indicators(ev.to_raw(y0)),dtype=torch.float32)
 obs_validation=ev.indicators(ev.to_raw(y1))
 def score(m,step):
  rec=J.fit_recal(*M.predict(m,xm),ym);pred=M.predict(m,x1)
  ps=[probabilities(pred,rec,y1,ev,400,s) for s in [715,716]]
  error=float(((ps[0]-tp[0])*(ps[1]-tp[1])).mean())
  median=pred[0]+J.marg_sd(pred[1],pred[2])*rec.med
  mase=float((np.abs(ev.to_raw(median)-ev.to_raw(y1))/ev.scale).mean())
  observed=float(((ps[0]-obs_validation)*(ps[1]-obs_validation)).mean())
  return dict(step=step,teacher_error=error,observed_brier=observed,mase=mase,dmase_pct=100*(mase/fp_mase-1)),rec
 rows=[];states={};histories={}
 for index,(bits,aliases) in enumerate(unique.items()):
  initial=Q.quantised_model(teacher,bits);initial_score,initial_rec=score(initial,0)
  for arm in ARMS:
   name=f'c{index}_{arm}';m=quant_train(teacher,bits)
   with torch.no_grad():
    for lhs,rhs in zip(m(xv),initial(xv)):assert torch.allclose(lhs,rhs,rtol=1e-5,atol=1e-6)
   mapS=RecalMap(initial_rec);history=[dict(initial_score)];best=dict(initial_score);state=copy.deepcopy(m.state_dict())
   opt=torch.optim.Adam(m.parameters(),lr=1e-4)
   g_data=torch.Generator().manual_seed(91300+a.seed);g_event=torch.Generator().manual_seed(92300+a.seed);batch_hash=hashlib.sha256()
   for step in range(1,301):
    ix=torch.randint(len(xt),(64,),generator=g_data);batch_hash.update(ix.numpy().tobytes());pred=m(xt[ix]);target=tuple(z[ix] for z in t0)
    loss=gaussian_loss(pred,target)
    if arm!='Generic':
     diffs=[]
     for ensemble in range(2):
      e1=torch.randn(64,32,m.r,generator=g_event);e2=torch.randn(64,32,m.d,generator=g_event)
      ps=soft_events(samples(pred,mapS,e1,e2),ev).mean(1)
      alpha=MIXES[arm]
      if alpha<1.:
       with torch.no_grad():teacher_probability=soft_events(samples(target,mapT,e1,e2),ev).mean(1)
      else:teacher_probability=None
      pt=blended_target(alpha,teacher_probability,obs_train[ix])
      diffs.append(ps-pt)
     loss=loss+10*(diffs[0]*diffs[1]).mean()
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    with torch.no_grad():
     for param in M.anchor_params(m):param.copy_(param.half().float())
    if step%50==0:
     record,rec=score(m,step);history.append(record)
     picked,_=choose([best,record])
     if picked is record:best=record;state=copy.deepcopy(m.state_dict())
     if arm!='Generic':mapS=RecalMap(rec)
   plain=plain_model(teacher,state);size=Q.verify_roundtrip(plain,bits);assert size<=budget
   qm=Q.quantised_model(plain,bits);m.load_state_dict(state)
   with torch.no_grad():
    for lhs,rhs in zip(m(xv),qm(xv)):assert torch.allclose(lhs,rhs,rtol=1e-5,atol=1e-6)
   check,_=score(qm,best['step'])
   for key in ['teacher_error','observed_brier','mase','dmase_pct']:assert abs(check[key]-best[key])<1e-6,(name,key,check[key],best[key])
   blob=Q.pack_model(plain,bits);path=stem.with_name(stem.name+'_'+name+'.bin');path.write_bytes(blob)
   row=dict(name=name,arm=arm,aliases=aliases,bits=list(bits),**best,bytes=size,
    blob_sha256=sha(path),blob_file=path.name,minibatch_sha256=batch_hash.hexdigest(),
    event_rng_state_sha256=hashlib.sha256(g_event.get_state().numpy().tobytes()).hexdigest() if arm!='Generic' else None)
   rows.append(row);states[name]=state;histories[name]=history
   print(a.dataset,a.seed,name,'step',best['step'],'dmase',round(best['dmase_pct'],3),'brier',best['observed_brier'],'seconds',round(time.time()-start,1),flush=True)
 # Endpoint/control replay is required before a new selection is accepted.
 for old in prior['candidates']:
  current=next(r for r in rows if r['name']==old['name'])
  assert current['blob_sha256']==old['blob_sha256'] and current['step']==old['step']
  assert histories[old['name']]==prior['histories'][old['name']]
  assert current['minibatch_sha256']==old['minibatch_sha256'] and current['event_rng_state_sha256']==old['event_rng_state_sha256']
 chosen,feasible=choose(rows);statefile=stem.with_name(stem.name+'_states.pt');torch.save(states,statefile)
 arm_choices={arm:dict(zip(['selected','feasible'],choose([r for r in rows if r['arm']==arm]))) for arm in ARMS}
 mixed_choice,mixed_feasible=choose([r for r in rows if r['arm'].startswith('Mix')])
 record=dict(mixed_choice=dict(selected=mixed_choice,feasible=mixed_feasible),endpoint_controls_exactly_replayed=True,preflight_sha256=sha(preflight),prior_selection_sha256=sha(prior_path),dataset=a.dataset,seed=a.seed,budget=budget,selected=chosen,candidates=rows,arm_choices=arm_choices,
  feasible_point_accuracy=feasible,histories=histories,seconds=time.time()-start,window_access=accessed,
  roles={k:v.tolist() for k,v in role.items()},development_fp_mase=fp_mase,checkpoint_sha256=sha(checkpoint),
  states_sha256=sha(statefile),source_sha256=sha(__file__),protocol_sha256=sha(Path(C.ROOT)/'protocols/review_mixed_refine.md'),
  input_hashes={str(p):sha(p) for p in [meta_path,interaction_path,prior_path,preflight,*[Path(__file__).with_name(n+'.py') for n in ['review_refine','review_mixed_loss','review_interaction','config','data','model','quant','jointeval','fresh_paths']]]},
  status='Development maps and weights use selection origins only; final calibration excluded from this command; all tests reused')
 dest.write_text(json.dumps(record,indent=2)+'\n');dest.with_suffix('.sha256').write_text(sha(dest)+'\n')
 print('FROZEN',a.dataset,a.seed,chosen['name'],feasible,round(time.time()-start,1),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('dataset',choices=C.DATASETS);p.add_argument('seed',type=int,choices=C.SEEDS);develop(p.parse_args())

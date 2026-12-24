"""Verify all blend candidates, exact old controls and the global pre-test freeze."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from math import comb
import config as C
import model as M
import quant as Q
import jointeval as J
from review_refine import RecalMap
from review_observed_refine_eval import load_blob
import fresh_paths as P
from review_mixed_refine import OUT as DEVELOP,origins,choose,sha,ARMS

torch.set_num_threads(1);rng=np.random.default_rng(17731)
score_checks=0
for prob in [0.,.1,.5,.9,1.]:
    weights=np.array([comb(3,k)*prob**k*(1-prob)**(3-k) for k in range(4)])
    for outcome in [0.,1.]:
        values=np.arange(4)/3-outcome
        expected=float(np.sum(values[:,None]*values[None,:]*weights[:,None]*weights[None,:]))
        assert abs(expected-(prob-outcome)**2)<1e-14
        score_checks+=1
rec=J.Recal(rng.standard_t(5,size=(500,6)))
z=np.concatenate([rng.normal(size=(300,6)),np.full((1,6),-8.),np.full((1,6),8.),np.repeat(rec.g[:,None],6,axis=1)]).astype('float32')
a=RecalMap(rec)(torch.from_numpy(z)).numpy();b=rec.map(z)
assert np.allclose(a,b,rtol=3e-5,atol=3e-5),np.max(np.abs(a-b))
x=torch.tensor(z,requires_grad=True);RecalMap(rec)(x).sum().backward();assert torch.isfinite(x.grad).all() and (x.grad>=0).all()
roles_by_dataset={ds:origins(P._setup(ds)[0]["splits"]) for ds in C.DATASETS}
files=sorted(DEVELOP.glob('*_selection.json'));assert len(files)==20;count=0
for f in files:
    s=json.loads(f.read_text());assert hashlib.sha256(f.read_bytes()).hexdigest()==f.with_suffix('.sha256').read_text().strip()
    ds,seed=s['dataset'],s['seed'];statepath=DEVELOP/f'{ds}_s{seed}_states.pt'
    expected={k:v.tolist() for k,v in roles_by_dataset[ds].items()};assert s['roles']==expected
    assert s['window_access']==[dict(role=k,origins=expected[k]) for k in ['map','train','validation']]
    target_sets={k:set((v[:,None]+np.arange(1,C.HORIZON+1)).ravel()) for k,v in roles_by_dataset[ds].items()}
    for left,right in [('map','train'),('map','validation'),('train','validation')]:assert target_sets[left].isdisjoint(target_sets[right])
    for arm,choice in s['arm_choices'].items():
        best,ok=choose([r for r in s['candidates'] if r['arm']==arm]);assert choice==dict(selected=best,feasible=ok)
    assert set(s['arm_choices'])==set(ARMS)
    mixed,eligible=choose([r for r in s['candidates'] if r['arm'].startswith('Mix')]);assert s['mixed_choice']==dict(selected=mixed,feasible=eligible)
    assert s['endpoint_controls_exactly_replayed'] and s['prior_selection_sha256']==sha(DEVELOP.parent/'review_observed_refine'/f.name)
    assert s['preflight_sha256']==sha(DEVELOP/'preflight.json')
    best,ok=choose(s['candidates']);assert best==s['selected'] and ok==s['feasible_point_accuracy']
    for path,digest in s['input_hashes'].items():assert sha(path)==digest
    for r in s['candidates']:
        assert [v['step'] for v in s['histories'][r['name']]]==list(range(0,301,50))
        best,ok=choose(s['histories'][r['name']]);assert r['step']==best['step'] and r['observed_brier']==best['observed_brier']
    assert len({r['minibatch_sha256'] for r in s['candidates']})==1
    assert len({r['event_rng_state_sha256'] for r in s['candidates'] if r['arm']!='Generic'})==1
    oldfile=DEVELOP.parent/'review_observed_refine'/f.name
    old=json.loads(oldfile.read_text());assert sha(oldfile)==oldfile.with_suffix('.sha256').read_text().strip()
    for r in s['candidates']:
        if r['arm'] in ['Generic','TeacherEvent','ObservedEvent']:
            previous=r['name']
            assert r['blob_sha256']==next(z['blob_sha256'] for z in old['candidates'] if z['name']==previous)
            for new,prior in zip(s['histories'][r['name']],old['histories'][previous]):
                for key in ['step','teacher_error','observed_brier','mase','dmase_pct']:assert abs(new[key]-prior[key])<1e-8,(f.name,r['name'],key)
    assert sha(Path(C.ROOT)/'protocols/review_mixed_refine.md')==s['protocol_sha256']
    assert sha(Path(__file__).with_name('review_mixed_refine.py'))==s['source_sha256']
    assert sha(Path(C.CACHE)/'models'/f'{ds}_s{seed}.pt')==s['checkpoint_sha256']
    assert hashlib.sha256(statepath.read_bytes()).hexdigest()==s['states_sha256']
    states=torch.load(statepath,weights_only=True)
    checkpoint=torch.load(Path(C.CACHE)/'models'/f'{ds}_s{seed}.pt',weights_only=True)
    d=checkpoint['head_mu.weight'].shape[0];inp=checkpoint['inp.weight'].shape[1]
    teacher=M.build(ds,inp,d,d//C.HORIZON);teacher.load_state_dict(checkpoint);teacher.eval()
    for r in s['candidates']:
        teacher.load_state_dict(states[r['name']]);blob=(DEVELOP/r['blob_file']).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==r['blob_sha256']
        assert Q.pack_model(teacher,r['bits'])==blob
        assert len(blob)==r['bytes']<=s['budget']
        decoded=load_blob(teacher,blob);reference=Q.quantised_model(teacher,r['bits'])
        xx=torch.from_numpy(rng.normal(size=(7,inp)).astype('float32'))
        with torch.no_grad():
            for left,right in zip(decoded(xx),reference(xx)):assert torch.equal(left,right)
        count+=1
result=dict(source_sha256=sha(__file__),selections=20,packed_candidates=count,packed_forward_bit_exact=True,matched_minibatch_rng=True,matched_event_rng=True,prior_control_training_curves_reproduced=True,development_target_roles_disjoint=True,development_windows_exclude_final_calibration_and_test=True,
    independent_product_brier_exact_expectation_checks=score_checks,
    all_selection_hashes={f.name:sha(f) for f in files},
    recalibration_max_absolute_error=float(np.max(np.abs(a-b))),finite_monotone_recalibration_gradient=True)
(DEVELOP/'independent_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

# Freeze before any final-map fit or test construction. Preserve an existing freeze.
import datetime
paths=[*files,DEVELOP/'independent_checks.json',DEVELOP/'preflight.json',Path(__file__),Path(__file__).with_name('review_mixed_refine.py'),Path(__file__).with_name('review_mixed_loss.py'),Path(C.ROOT)/'protocols/review_mixed_refine.md']
frozen={str(p):sha(p) for p in paths};dest=DEVELOP/'inputs_frozen.json'
if dest.exists():assert json.loads(dest.read_text())['input_sha256']==frozen
else:dest.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),input_sha256=frozen,scope='All twenty blended-target selections and independent checks before test construction'),indent=2)+'\n')
print('GLOBAL FREEZE',len(frozen),'files')

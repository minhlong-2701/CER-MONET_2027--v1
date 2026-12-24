"""Independent representation and interpolation checks for the refinement artifact."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import config as C
import model as M
import quant as Q
import jointeval as J
from review_refine import RecalMap
from review_recal_refine_eval import DEVELOP,load_blob
import fresh_paths as P
from review_recal_refine import origins,choose,sha

torch.set_num_threads(1);rng=np.random.default_rng(17731)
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
    best,ok=choose(s['candidates']);assert best==s['selected'] and ok==s['feasible_point_accuracy']
    for path,digest in s['input_hashes'].items():assert sha(path)==digest
    for r in s['candidates']:
        best,ok=choose(s['histories'][r['name']]);assert r['step']==best['step'] and r['teacher_error']==best['teacher_error']
    for r in s['candidates']:
        if r['arm']=='FixedEvent':
            other=r['name'].replace('FixedEvent','RefitEvent')
            assert s['histories'][r['name']][:2]==s['histories'][other][:2]
    assert sha(Path(C.ROOT)/'protocols/review_recal_refine.md')==s['protocol_sha256']
    assert sha(Path(__file__).with_name('review_recal_refine.py'))==s['source_sha256']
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
result=dict(selections=20,packed_candidates=count,packed_forward_bit_exact=True,development_target_roles_disjoint=True,development_windows_exclude_final_calibration_and_test=True,
    all_selection_hashes={f.name:sha(f) for f in files},
    recalibration_max_absolute_error=float(np.max(np.abs(a-b))),finite_monotone_recalibration_gradient=True)
(DEVELOP/'independent_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

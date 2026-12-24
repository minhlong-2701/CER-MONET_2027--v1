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
from review_refine_eval import DEVELOP,load_blob

torch.set_num_threads(1);rng=np.random.default_rng(17731)
rec=J.Recal(rng.standard_t(5,size=(500,6)))
z=np.concatenate([rng.normal(size=(300,6)),np.full((1,6),-8.),np.full((1,6),8.),np.repeat(rec.g[:,None],6,axis=1)]).astype('float32')
a=RecalMap(rec)(torch.from_numpy(z)).numpy();b=rec.map(z)
assert np.allclose(a,b,rtol=3e-5,atol=3e-5),np.max(np.abs(a-b))
x=torch.tensor(z,requires_grad=True);RecalMap(rec)(x).sum().backward();assert torch.isfinite(x.grad).all() and (x.grad>=0).all()
files=sorted(DEVELOP.glob('*_selection.json'));assert len(files)==20;count=0
for f in files:
    s=json.loads(f.read_text());assert hashlib.sha256(f.read_bytes()).hexdigest()==f.with_suffix('.sha256').read_text().strip()
    ds,seed=s['dataset'],s['seed'];statepath=DEVELOP/f'{ds}_s{seed}_states.pt'
    assert hashlib.sha256(statepath.read_bytes()).hexdigest()==s['states_sha256']
    states=torch.load(statepath,weights_only=True)
    checkpoint=torch.load(Path(C.CACHE)/'models'/f'{ds}_s{seed}.pt',weights_only=True)
    d=checkpoint['head_mu.weight'].shape[0];inp=checkpoint['inp.weight'].shape[1]
    teacher=M.build(ds,inp,d,d//C.HORIZON);teacher.load_state_dict(checkpoint);teacher.eval()
    for r in s['candidates']:
        teacher.load_state_dict(states[r['name']]);blob=(DEVELOP/r['blob_file']).read_bytes()
        assert Q.pack_model(teacher,r['bits'])==blob
        assert len(blob)==r['bytes']<=s['budget']
        decoded=load_blob(teacher,blob);reference=Q.quantised_model(teacher,r['bits'])
        xx=torch.from_numpy(rng.normal(size=(7,inp)).astype('float32'))
        with torch.no_grad():
            for left,right in zip(decoded(xx),reference(xx)):assert torch.equal(left,right)
        count+=1
result=dict(selections=20,packed_candidates=count,packed_forward_bit_exact=True,
    recalibration_max_absolute_error=float(np.max(np.abs(a-b))),finite_monotone_recalibration_gradient=True)
(DEVELOP/'independent_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

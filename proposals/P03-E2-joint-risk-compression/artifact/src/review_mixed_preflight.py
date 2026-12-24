"""Exact correlated-ensemble enumeration and independent blend gradient identities."""
from pathlib import Path
import hashlib,itertools,json
import numpy as np
import torch
import config as C
from review_mixed_loss import blended_target
ROOT=Path(C.ROOT);OUT=ROOT/'results/review_mixed_refine';OUT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
torch.set_num_threads(1);checks=0;gradient_checks=0;maximum=0.
# Within each ensemble, teacher/student may be correlated through shared variates.
# Enumerate three iid paired Bernoulli draws, then two independent ensembles.
states=np.array(list(itertools.product([0,1],repeat=2)))
for pq,pt,p11 in [(0.,0.,0.),(.2,.4,.15),(.7,.3,.1),(.5,.5,.5),(1.,1.,1.)]:
    masses=np.array([1-pq-pt+p11,pt-p11,pq-p11,p11]);assert masses.min()>-1e-15
    draws=np.array(list(itertools.product(range(4),repeat=3)))
    probabilities=masses[draws].prod(1);means=states[draws].mean(1)
    for y in [0.,1.]:
        for alpha in [0.,.25,.5,.75,1.]:
            target=blended_target(alpha,torch.tensor(means[:,1]),torch.full((len(means),),y,dtype=torch.float64)).numpy()
            d=means[:,0]-target
            actual=float(np.sum(d[:,None]*d[None,:]*probabilities[:,None]*probabilities[None,:]))
            expected=(pq-((1-alpha)*pt+alpha*y))**2
            error=abs(actual-expected);assert error<1e-13;maximum=max(maximum,error);checks+=1
            q=torch.tensor([.13,.79],dtype=torch.float64,requires_grad=True)
            t=torch.tensor([.22,.67],dtype=torch.float64);obs=torch.full((2,),y,dtype=torch.float64)
            blended=q-blended_target(alpha,t,obs);loss=blended.prod();gradient=torch.autograd.grad(loss,q)[0]
            independent=torch.tensor([q.detach()[1]-(1-alpha)*t[1]-alpha*y,q.detach()[0]-(1-alpha)*t[0]-alpha*y])
            weighted=alpha*(q-obs).prod()+(1-alpha)*(q-t).prod()
            weighted_gradient=torch.autograd.grad(weighted,q)[0]
            assert torch.allclose(gradient,independent,rtol=0,atol=1e-14)
            assert torch.allclose(gradient,weighted_gradient,rtol=0,atol=1e-14)
            assert torch.isfinite(gradient).all();gradient_checks+=1
            if alpha in [0.,1.]:assert torch.equal(blended,q-(t if alpha==0 else obs))
sources=[Path(__file__),Path(__file__).with_name('review_mixed_loss.py'),Path(__file__).with_name('review_mixed_refine.py'),ROOT/'protocols/review_mixed_refine.md']
record=dict(passed=True,expectation_checks=checks,gradient_checks=gradient_checks,maximum_expectation_error=maximum,
    endpoints_bit_exact=True,correlated_teacher_student_enumerated=True,sources={str(p):sha(p) for p in sources})
(OUT/'preflight.json').write_text(json.dumps(record,indent=2)+'\n');print(record)

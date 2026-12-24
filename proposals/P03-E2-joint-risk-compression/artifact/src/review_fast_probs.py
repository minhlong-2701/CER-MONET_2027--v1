"""Memory-bounded evaluation with exactly the original 64-origin RNG blocks."""
import numpy as np
import jointeval as J

def probabilities(pred,rec,y,ev,samples,seed):
    mu,F,D=pred;W,d=mu.shape;rank=F.shape[2]
    out=np.empty((W,len(ev.names)),dtype=np.float32)
    sd=J.marg_sd(F,D)
    for c0 in range(0,W,64):
        w=min(64,W-c0)
        rng=np.random.default_rng([seed,0,c0//64])
        e1=rng.standard_normal((w,samples,rank));e2=rng.standard_normal((w,samples,d))
        # Splitting deterministic window-separable calculations does not change
        # the generated variates or arithmetic reductions along sample dimensions.
        for j in range(0,w,8):
            sl=slice(c0+j,c0+min(j+8,w));ss=slice(j,min(j+8,w))
            z=(np.einsum('wdr,wsr->wsd',F[sl],e1[ss])+np.sqrt(D[sl])[:,None,:]*e2[ss])/sd[sl,None,:]
            x=mu[sl,None,:]+sd[sl,None,:]*rec.map(z)
            out[sl]=ev.indicators(ev.to_raw(x)).mean(1)
    return out

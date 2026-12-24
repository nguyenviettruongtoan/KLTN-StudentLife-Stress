"""Continuous TOA, Dehghani & Trojovsky 2021, Eqs 3–11.
Choices: coordinate-independent random draws; box clipping; skip empty better set.
Return best population member (centroid probes do not become members).
"""
import numpy as np

def decode(x):
    return np.asarray(x) >= .5

def optimize(fun, d, seed=11, population=10, iterations=20, budget=None,
             method='toa', lower=0., upper=1.):
    assert method in ('toa','random') and population>=2 and iterations>=1
    cap = budget if budget is not None else population+4*population*iterations
    assert cap>=population
    rng=np.random.default_rng(seed)
    X=rng.uniform(lower,upper,(population,d)); F=np.full(population,np.inf)
    trace=[]; incumbent=np.inf; best=None
    def ev(x,phase,it,parent=None):
        nonlocal incumbent,best
        x=np.clip(x,lower,upper); value=float(fun(x))
        if not np.isfinite(value):raise ValueError('Nonfinite fitness')
        eligible=phase!='centroid'
        if eligible and value<incumbent:incumbent=value;best=x.copy()
        trace.append(dict(evaluation=len(trace)+1,iteration=it,phase=phase,
            loss=value,best_loss=incumbent,selected=int(decode(x).sum()),
            mask_changed=None if parent is None else bool(np.any(decode(x)!=decode(parent))),
            accepted=None if parent is None or not eligible else False))
        return x,value
    for i in range(population):X[i],F[i]=ev(X[i],'initial',0)
    if method=='random':
        while len(trace)<cap:ev(rng.uniform(lower,upper,d),'random',0)
        return best,incumbent,trace
    for t in range(1,iterations+1):
        S=X[np.argmin(F)].copy() # Eq.3, once per iteration
        for i in range(population):
            if len(trace)>=cap:break
            parent=X[i].copy()
            z,v=ev(parent+rng.random(d)*(S-rng.integers(1,3,d)*parent),'supervisor',t,parent) # Eq.4,6
            if v<F[i]:X[i],F[i]=z,v;trace[-1]['accepted']=True # Eq.5
            better=np.flatnonzero(F<F[i])
            if len(better) and len(trace)<cap:
                M=X[better].mean(0);_,fm=ev(M,'centroid',t) # Eq.7; counts as request
                if len(trace)<cap:
                    parent=X[i].copy()
                    z,v=ev(parent+rng.random(d)*(M-rng.integers(1,3,d)*parent)*np.sign(F[i]-fm),'sharing',t,parent) # Eq.8
                    if v<F[i]:X[i],F[i]=z,v;trace[-1]['accepted']=True # Eq.9
            if len(trace)>=cap:break
            parent=X[i].copy()
            z,v=ev(parent+rng.uniform(-.01,.01,d)*parent,'individual',t,parent) # Eq.10
            if v<F[i]:X[i],F[i]=z,v;trace[-1]['accepted']=True # Eq.11
        if len(trace)>=cap:break
    j=np.argmin(F)
    return X[j].copy(),float(F[j]),trace

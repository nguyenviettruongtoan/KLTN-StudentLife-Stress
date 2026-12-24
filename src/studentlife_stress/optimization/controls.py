import numpy as np

def matched_random(objective,d,k,seed,budget):
 """Conditional control: same cardinality as TOA, using inner objective only."""
 assert 1<=k<=d
 rng=np.random.default_rng(seed);best=None;loss=np.inf;trace=[]
 for t in range(budget):
  x=np.zeros(d);x[rng.choice(d,k,replace=False)]=1.;v=float(objective(x))
  if v<loss:best=x.copy();loss=v
  trace.append(dict(evaluation=t+1,iteration=0,phase='random_matched_k',loss=v,best_loss=loss,selected=k,mask_changed=None,accepted=None))
 return best,loss,trace

import numpy as np

def select(data,k):
 za,zb,names,scores,bundle=data
 if k=='all':idx=np.arange(za.shape[1])
 else:
  # Equivalent SelectKBest with deterministic stable tie resolution.
  idx=np.sort(np.argsort(scores,kind='stable')[-min(int(k),za.shape[1]):])
 return za[:,idx],zb[:,idx],names[idx],dict(bundle,indices=idx)


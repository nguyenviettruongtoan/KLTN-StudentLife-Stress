from pathlib import Path
import numpy as np,pandas as pd
from studentlife_stress.optimization.toa import optimize

def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
 funcs={'sphere':(lambda x:np.sum(x*x),-100,100),
 'rastrigin':(lambda x:10*len(x)+np.sum(x*x-10*np.cos(2*np.pi*x)),-5.12,5.12),
 'rosenbrock':(lambda x:np.sum(100*(x[1:]-x[:-1]**2)**2+(x[:-1]-1)**2),-5,10)}
 for name,(fun,lo,hi) in funcs.items():
  for seed in [11,22,33,44,55]:
   x,f,t=optimize(fun,10,seed,population=20,iterations=100,lower=lo,upper=hi)
   for method,result in [('toa',(x,f,t)),('random',optimize(fun,10,seed,population=20,iterations=100,budget=len(t),method='random',lower=lo,upper=hi))]:
    _,value,tr=result;pd.DataFrame(tr).to_csv(out/f'{name}_{method}_{seed}.csv',index=False)
    rows.append(dict(function=name,method=method,seed=seed,best_value=value,evaluations=len(tr)))
 pd.DataFrame(rows).to_csv(out/'benchmark_summary.csv',index=False)
if __name__=='__main__':
 import sys;run(sys.argv[1])

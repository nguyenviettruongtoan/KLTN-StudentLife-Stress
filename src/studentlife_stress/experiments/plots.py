from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def render(out, task_root=None):
 task_root=Path(task_root) if task_root is not None else Path(out)
 out=Path(out);figs=out/'figures';figs.mkdir(exist_ok=True);df=pd.read_csv(out/'results.csv')
 metrics=['accuracy','macro_precision','macro_recall','macro_f1','auc_ovr_macro','recall_low','recall_medium','recall_high','selected_raw','seconds']
 # First average optimizer seeds WITHIN fold, then summarize across folds.
 fm=df.groupby(['model','method','fold'])[metrics].mean().reset_index();fm.to_csv(out/'fold_means.csv',index=False)
 summary=fm.groupby(['model','method'])[metrics].agg(['mean','std']);summary.to_csv(out/'summary_across_folds.csv')
 df.groupby(['model','method','seed'])[metrics].mean().to_csv(out/'means_by_seed.csv')
 fig,axes=plt.subplots(2,2,figsize=(14,10))
 for ax,(model,data) in zip(axes.flat,fm.groupby('model',sort=False)):
  methods=data.method.unique();vals=[data[data.method==m].macro_f1.to_numpy() for m in methods]
  ax.bar(range(len(methods)),[v.mean() for v in vals],alpha=.5)
  for j,v in enumerate(vals):ax.scatter([j]*len(v),v,color='black',s=15)
  ax.set_xticks(range(len(methods)),methods,rotation=35,ha='right');ax.set_ylim(0,1);ax.set_title(model);ax.set_ylabel('Outer Macro-F1 (dots: fold means)')
 fig.tight_layout();fig.savefig(figs/'01_macro_f1_by_fold.png',dpi=160);plt.close(fig)
 rows=[];phase=[];pairs=[]
 for _,r in df.iterrows():
  folder=task_root/r.tag;sel=json.loads((folder/'selected_features.json').read_text())
  for name in sel['raw']:rows.append(dict(model=r.model,method=r.method,fold=r.fold,seed=r.seed,feature=name))
  p=folder/'search_trace.csv'
  if p.exists():
   t=pd.read_csv(p)
   for name,d in t.groupby('phase'):
    phase.append(dict(tag=r.tag,phase=name,requests=len(d),mask_change_rate=d.mask_changed.mean(),accept_rate=d.accepted.mean(),last_iteration=int(t.iteration.max())))
 pd.DataFrame(rows).to_csv(out/'selected_features_long.csv',index=False);pd.DataFrame(phase).to_csv(out/'stage_diagnostics.csv',index=False)
 s=pd.DataFrame(rows);s=s[s.method=='toa'];counts=s.groupby(['model','feature']).size().rename('selected_count').reset_index();counts.to_csv(out/'toa_feature_counts.csv',index=False)
 for model in df.model.unique():
  toa=df[(df.model==model)&(df.method=='toa')]
  for _,r in toa.iterrows():
   for method in df.method.unique():
    if method=='toa':continue
    other=df[(df.model==model)&(df.method==method)&(df.fold==r.fold)]
    if len(other)>1:other=other[other.seed==r.seed]
    if len(other)==1:
     q=other.iloc[0];pairs.append(dict(model=model,fold=r.fold,seed=r.seed,comparison=method,delta_f1=r.macro_f1-q.macro_f1,delta_accuracy=r.accuracy-q.accuracy,delta_auc=r.auc_ovr_macro-q.auc_ovr_macro))
 pd.DataFrame(pairs).to_csv(out/'paired_differences.csv',index=False)
 fig,axes=plt.subplots(2,2,figsize=(12,8))
 for ax,model in zip(axes.flat,df.model.unique()):
  for _,r in df[(df.model==model)&df.method.isin(['toa','random','random_matched_k'])].iterrows():
   t=pd.read_csv(task_root/r.tag/'search_trace.csv');color={'toa':'tab:blue','random':'tab:orange','random_matched_k':'tab:green'}[r.method];ax.plot(t.evaluation,t.best_loss,color=color,alpha=.25)
  ax.set_title(model);ax.set_xlabel('Fitness requests');ax.set_ylabel('Best eligible J')
 fig.suptitle('TOA blue | Random orange | Random matched k green');fig.tight_layout();fig.savefig(figs/'02_convergence.png',dpi=160);plt.close(fig)

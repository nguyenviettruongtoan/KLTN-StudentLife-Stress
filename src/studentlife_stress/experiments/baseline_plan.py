import random
from studentlife_stress.models.baselines import configs

def structural(kind):
 # Six original settings (without weighting) + six deterministic additions.
 old=[{k:v for k,v in p.items() if k not in ['class_weight','k']} for p in configs(kind,'all') if p['class_weight'] is None]
 spaces={
 'tree':dict(depth=[2,3,4,6,8,None],leaf=[2,3,5,8,12],criterion=['gini','entropy'],ccp_alpha=[0,.001,.01]),
 'rf':dict(depth=[2,3,4,6,8,None],leaf=[2,3,5,8,12],trees=[200,400],max_features=['sqrt',.3,1.]),
 'svm_rbf':dict(C=[.03,.1,.3,1,3,10,30,100],gamma=['scale',.0001,.001,.01,.1]),
 'xgb':dict(depth=[1,2,3,4],rate=[.02,.05,.1],reg_lambda=[1,10,50,100],trees=[150,300],child=[3,5,10],subsample=[.8,1.],colsample=[.8,1.])}
 defaults={'tree':dict(criterion='gini',ccp_alpha=0),'rf':dict(trees=200,max_features='sqrt'),'svm_rbf':{},'xgb':dict(trees=150,child=3,subsample=1.,colsample=1.)}[kind]
 rng=random.Random(20260924);items=[dict(defaults,**p) for p in old]
 while len(items)<12:
  p={k:rng.choice(v) for k,v in spaces[kind].items()}
  if p not in items:items.append(p)
 return items


def jobs():
 out=[]
 for kind in ['tree','rf','svm_rbf','xgb']:
  for label,subset,branch in [('reference_full','full','all'),('reference_compact','compact','all'),('reference_kbest','full','kbest')]:
   out.append(dict(tag=kind+'__'+label,model=kind,subset=subset,scaler='robust',purpose=label,candidates=configs(kind,branch)))
  expanded=[dict(p,class_weight=w,k=k) for p in structural(kind) for w in [None,'balanced'] for k in [3,5,10,20,50,100]]
  out.append(dict(tag=kind+'__expanded_kbest',model=kind,subset='full',scaler='robust',purpose='expanded_kbest',candidates=expanded))
  if kind=='svm_rbf':out.append(dict(tag=kind+'__expanded_standard',model=kind,subset='full',scaler='standard',purpose='scaler_comparison',candidates=expanded))
  if kind in ['rf','svm_rbf']:
   for subset in ['stress_only','stress_sleep','compact_no_audio','compact_no_stress','full_no_baseline']:
    out.append(dict(tag=kind+'__'+subset,model=kind,subset=subset,scaler='robust',purpose='feature_groups',candidates=configs(kind,'kbest' if subset=='full_no_baseline' else 'all')))
 return out


import json
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score,roc_auc_score,confusion_matrix

def build(out):
 out=Path(out);records=[];trials=[]
 for p in sorted((out/'checkpoints').glob('*/done.json')):records+=json.loads(p.read_text(encoding="utf-8"))["result"]
 for p in sorted((out/'checkpoints').glob('*/trial_*.json')):trials.append(json.loads(p.read_text(encoding="utf-8"))["trial"])
 if (out/'controls.json').exists():records+=json.loads((out/'controls.json').read_text())
 if not records:return
 f=pd.DataFrame([r['metrics'] for r in records]);assert not f.duplicated(['tag','variant','fold']).any()
 preds=[];features=[]
 for r in records:
  identity={k:r['metrics'][k] for k in ['tag','variant','fold']}
  preds.extend([dict(**identity,**p) for p in r['predictions']]);features.extend([dict(**identity,**p) for p in r['features']])
 o=pd.DataFrame(preds);sf=pd.DataFrame(features);assert not o.duplicated(['tag','variant','row']).any()
 for key,d in o.groupby(['tag','variant','fold']):
  rr=f.set_index(['tag','variant','fold']).loc[key]
  assert abs(f1_score(d.true,d.predicted,labels=[0,1,2],average='macro',zero_division=0)-rr.macro_f1)<1e-10
  assert abs(np.mean([roc_auc_score(d.true==k,d['score_'+c]) for k,c in enumerate(['low','medium','high'])])-rr.macro_auc)<1e-10
 f.to_csv(out/'fold_metrics.csv',index=False);o.to_csv(out/'oof_predictions.csv',index=False);sf.to_csv(out/'selected_features_by_fold.csv',index=False)
 t=pd.DataFrame(trials);flat=[]
 for r in trials:flat.append(dict(**{k:v for k,v in r.items() if k!='params'},**{'param_'+k:v for k,v in r['params'].items()}))
 ft=pd.DataFrame(flat);ft.to_csv(out/'search_trials.csv',index=False)
 # Profiles are maxima over nuisance parameters WITHIN inner CV, not independent performance.
 profiles=[]
 for (tag,fold),d in ft.groupby(['tag','fold']):
  for col in [c for c in ft if c.startswith('param_')]:
   for value,dd in d.groupby(col,dropna=False):
    profiles.append(dict(tag=tag,fold=fold,parameter=col[6:],value=str(value),inner_best_f1=dd.inner_f1.max(),inner_mean_f1=dd.inner_f1.mean(),candidates=len(dd)))
 pd.DataFrame(profiles).to_csv(out/'parameter_profiles_inner.csv',index=False)
 metrics=['accuracy','macro_precision','macro_recall','macro_f1','macro_auc','low_recall','medium_recall','high_recall','train_f1','n_features']
 s=f.groupby(['tag','variant'])[metrics].agg(['mean','std']).reset_index();s.columns=['_'.join(c).rstrip('_') for c in s.columns];s.to_csv(out/'summary_all_variants.csv',index=False)
 main=s[s.variant=='main'].copy();main.to_csv(out/'summary.csv',index=False)
 fm=f[f.variant=='main'];pairs=[]
 def pair(left,right,label):
  d=left.merge(right,on='fold',suffixes=('_a','_b'))
  for _,r in d.iterrows():pairs.append(dict(comparison=label,fold=r.fold,delta_f1=r.macro_f1_a-r.macro_f1_b,delta_accuracy=r.accuracy_a-r.accuracy_b,delta_high_recall=r.high_recall_a-r.high_recall_b))
 for kind in ['tree','rf','svm_rbf','xgb']:
  a=fm[fm.tag==kind+'__expanded_kbest'];b=fm[fm.tag==kind+'__reference_kbest'];pair(a,b,kind+': expanded - reference KBest')
  d=f[f.tag==kind+'__expanded_kbest'];pair(d[d.variant=='weight_balanced'],d[d.variant=='weight_None'],kind+': balanced - unweighted (retuned)')
 for kind in ['rf','svm_rbf']:
  for group in ['stress_only','stress_sleep','compact_no_audio','compact_no_stress']:
   pair(fm[fm.tag==kind+'__'+group],fm[fm.tag==kind+'__reference_compact'],kind+': '+group+' - compact')
  pair(fm[fm.tag==kind+'__full_no_baseline'],fm[fm.tag==kind+'__reference_kbest'],kind+': no_baseline - full KBest')
 pair(fm[fm.tag=='svm_rbf__expanded_standard'],fm[fm.tag=='svm_rbf__expanded_kbest'],'SVM: Standard - Robust (same candidate pool)')
 pd.DataFrame(pairs).to_csv(out/'paired_comparisons.csv',index=False)
 if len(sf):
  freq=sf[sf.variant=='main'].drop_duplicates(['tag','fold','raw_feature']).groupby(['tag','raw_feature']).size().rename('fold_count').reset_index()
  freq.to_csv(out/'raw_feature_frequency.csv',index=False)
 o.assign(correct=o.true==o.predicted).groupby(['tag','variant','uid']).agg(samples=('row','size'),accuracy=('correct','mean')).reset_index().to_csv(out/'errors_by_person.csv',index=False)
 cm=[]
 for (tag,variant),d in o.groupby(['tag','variant']):
  if variant!='main':continue
  mat=confusion_matrix(d.true,d.predicted,labels=[0,1,2])
  for i in range(3):
   for j in range(3):cm.append(dict(tag=tag,true=i,predicted=j,count=int(mat[i,j])))
 pd.DataFrame(cm).to_csv(out/'confusion_counts.csv',index=False)
 fig=out/'figures';fig.mkdir(exist_ok=True)
 def save(n):plt.tight_layout();plt.savefig(fig/n,dpi=170,bbox_inches='tight');plt.close()
 ff,axs=plt.subplots(1,3,figsize=(18,max(6,len(main)*.32)),sharey=True)
 for ax,k in zip(axs,['accuracy','macro_f1','macro_auc']):
  ax.barh(main.tag,main[k+'_mean'],xerr=main[k+'_std'].fillna(0),capsize=2);ax.set_xlim(0,1);ax.set_title(k+' outer CV (mean / fold SD)')
 save('01_model_comparison.png')
 plt.figure(figsize=(13,5));xx=np.arange(len(main));plt.plot(xx,main.train_f1_mean,'o-',label='Train F1');plt.plot(xx,main.macro_f1_mean,'o-',label='Outer F1');plt.xticks(xx,main.tag,rotation=90);plt.ylim(0,1);plt.legend();save('02_train_validation_gap.png')
 ff,axs=plt.subplots(2,2,figsize=(12,8))
 for ax,kind in zip(axs.flat,['tree','rf','svm_rbf','xgb']):
  d=f[(f.tag==kind+'__expanded_kbest')&f.variant.str.startswith('k_')].copy();d['k']=d.variant.str[2:].astype(int)
  q=d.groupby('k').macro_f1.agg(['mean','std']);ax.errorbar(q.index,q['mean'],yerr=q['std'].fillna(0),marker='o',capsize=3);ax.set_title(kind);ax.set_xlabel('K encoded columns, parameters retuned per K');ax.set_ylim(0,1)
 save('03_feature_count_sensitivity.png')
 rr=main[['low_recall_mean','medium_recall_mean','high_recall_mean']].to_numpy();ff,ax=plt.subplots(figsize=(8,max(6,len(main)*.32)));im=ax.imshow(rr,aspect='auto',vmin=0,vmax=1,cmap='Blues');ax.set_yticks(range(len(main)),main.tag);ax.set_xticks(range(3),['Low','Medium','High']);ax.set_title('Recall by class (fold mean)');ff.colorbar(im,ax=ax);save('04_class_recall.png')
 profiles=pd.DataFrame(profiles)
 # Selected configurations and exact feature lists are CSVs, no invented interpretation.
 selected=f[f.variant=='main'][['tag','fold','params','inner_f1','n_features']];selected.to_csv(out/'chosen_parameters.csv',index=False)
 costs=t.groupby('tag').agg(search_seconds=('seconds','sum'),completed_candidates=('trial','size')).reset_index();costs['inner_model_fits']=3*costs.completed_candidates;costs.to_csv(out/'search_costs.csv',index=False)
 ff,ax=plt.subplots(figsize=(10,max(6,len(costs)*.3)));ax.barh(costs.tag,costs.search_seconds/60);ax.set_xlabel('Search time (minutes, excludes outer refits)');save('05_search_runtime.png')
 folds_used=json.loads((out/'folds_used.json').read_text());expected_jobs=len(json.loads((out/'experiment_plan.json').read_text()));complete=len(fm)==expected_jobs*len(folds_used)+2*len(folds_used)
 if complete:assert o.groupby(['tag','variant']).size().eq(sum(len(f["validation"]) for f in folds_used)).all()
 (out/'completion.json').write_text(json.dumps(dict(complete=complete,expected_main_fold_tasks=expected_jobs*len(folds_used)+2*len(folds_used),completed_main_fold_tasks=len(fm),test_read=False,training_run_by='user'),indent=2))

if __name__=='__main__':
 import sys
 build(sys.argv[1])

"""Macro metrics and OvR scores; SVM scores are not probabilities."""
import numpy as np
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,f1_score,roc_auc_score,confusion_matrix
CLASSES=['low','medium','high']
def measures(y,p,score):
 pr,re,f,_=precision_recall_fscore_support(y,p,labels=range(3),average='macro',zero_division=0)
 d={'accuracy':accuracy_score(y,p),'macro_precision':pr,'macro_recall':re,'macro_f1':f}
 a=[]
 for c,name in enumerate(CLASSES):
  yy=(y==c).astype(int);auc=roc_auc_score(yy,score[:,c]) if len(np.unique(yy))==2 else np.nan
  pp,rr,ff,_=precision_recall_fscore_support(y,p,labels=[c],zero_division=0)
  d.update({f'{name}_precision':pp[0],f'{name}_recall':rr[0],f'{name}_f1':ff[0],f'{name}_auc':auc});a.append(auc)
 d['macro_auc']=np.mean(a);return d


def scores_of(m,z):
 raw=m.predict_proba(z) if hasattr(m,'predict_proba') else m.decision_function(z)
 return np.asarray(raw)[:,[list(m.classes_).index(i) for i in range(3)]]

def f1(y,p):return f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)

def toa_metrics(y,p,s):
 pr,re,f,_=precision_recall_fscore_support(y,p,labels=[0,1,2],average='macro',zero_division=0)
 auc=[roc_auc_score(y==c,s[:,c]) if len(np.unique(y==c))==2 else np.nan for c in range(3)]
 rec=precision_recall_fscore_support(y,p,labels=[0,1,2],zero_division=0)[1]
 return dict(accuracy=float(accuracy_score(y,p)),macro_precision=float(pr),macro_recall=float(re),macro_f1=float(f),auc_ovr_macro=float(np.mean(auc)),recall_low=float(rec[0]),recall_medium=float(rec[1]),recall_high=float(rec[2]))


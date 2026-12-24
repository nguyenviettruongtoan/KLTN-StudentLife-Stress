"""Raw-variable groups. Compact uses StandardScaler; V2 retains its chosen scaler."""
import warnings
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif
from .feature_sets import COMPACT
from .preprocessing import transform,feature_map
def prepare_compact(X,y,a,b):
 A=[];B=[];groups=[];ranks=[];names=[];offset=0
 for col in COMPACT:
  aa=X.iloc[a][[col]];bb=X.iloc[b][[col]]
  if aa.isna().all().all():groups.append([]);ranks.append(-np.inf);continue
  imp=SimpleImputer(strategy='median',add_indicator=True)
  za=imp.fit_transform(aa);zb=imp.transform(bb)
  scaler=StandardScaler();za=scaler.fit_transform(za);zb=scaler.transform(zb)
  keep=np.ptp(za,axis=0)>0;za=za[:,keep];zb=zb[:,keep]
  nn=imp.get_feature_names_out([col])[keep]
  groups.append(list(range(offset,offset+za.shape[1])));offset+=za.shape[1]
  names.extend(nn.tolist());A.append(za);B.append(zb)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',RuntimeWarning)
   fs=f_classif(za,y[a])[0] if za.shape[1] else np.array([])
  ranks.append(float(np.max(np.nan_to_num(fs,nan=-np.inf,posinf=1e100))) if len(fs) else -np.inf)
 A=np.concatenate(A,axis=1) if A else np.empty((len(a),0))
 B=np.concatenate(B,axis=1) if B else np.empty((len(b),0))
 assert np.isfinite(A).all() and np.isfinite(B).all()
 return dict(A=A,B=B,groups=groups,ranks=np.asarray(ranks),names=names,ya=y[a],yb=y[b])


def columns(data,mask):
 ids=[j for i,g in enumerate(data['groups']) if mask[i] for j in g]
 if not ids:return np.zeros((len(data['ya']),1)),np.zeros((len(data['yb']),1)),[]
 return data['A'][:,ids],data['B'][:,ids],[data['names'][j] for j in ids]


def rankmask(data,k):
 mask=np.zeros(58,bool);mask[np.argsort(-data['ranks'],kind='stable')[:k]]=True;return mask

def prepare_full(X,y,a,b,scaler):
 za,zb,names,ranks,bundle=transform(X,y,a,b,scaler)
 mapping=feature_map(bundle,names);lookup={col:i for i,col in enumerate(X.columns)};groups=[[] for _ in X.columns]
 for j,row in enumerate(mapping):
  if row['raw_feature'] not in lookup:raise ValueError('Unresolved raw group')
  groups[lookup[row['raw_feature']]].append(j)
 return dict(A=za,B=zb,groups=groups,names=names.tolist(),ranks=ranks,ya=y[a],yb=y[b],bundle=bundle,mapping=mapping)


def rank_encoded(data,k):
 ids=np.sort(np.argsort(data['ranks'],kind='stable')[-min(int(k),len(data['names'])):])
 return data['A'][:,ids],data['B'][:,ids],[data['names'][j] for j in ids],ids


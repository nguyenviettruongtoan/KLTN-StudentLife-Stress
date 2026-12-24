"""Models and parameter domains present in the source notebooks."""
import itertools
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
SEED=42
def estimator(kind,p):
 cw=p.get('class_weight')
 if kind=='dummy':return DummyClassifier(strategy='prior')
 if kind=='lr':return LogisticRegression(C=p['C'],class_weight=cw,max_iter=5000,solver='lbfgs',random_state=SEED)
 if kind=='tree':return DecisionTreeClassifier(max_depth=p['depth'],min_samples_leaf=p['leaf'],criterion=p.get('criterion','gini'),ccp_alpha=p.get('ccp_alpha',0),class_weight=cw,random_state=SEED)
 if kind=='xgb':return XGBClassifier(n_estimators=p.get('trees',150),max_depth=p['depth'],learning_rate=p['rate'],reg_lambda=p['reg_lambda'],min_child_weight=p.get("child",3),subsample=p.get("subsample",1),colsample_bytree=p.get("colsample",1),objective='multi:softprob',num_class=3,eval_metric='mlogloss',tree_method='hist',n_jobs=1,random_state=SEED)
 if kind=='rf':return RandomForestClassifier(n_estimators=p.get('trees',200),max_depth=p['depth'],min_samples_leaf=p['leaf'],max_features=p.get('max_features','sqrt'),class_weight=cw,random_state=SEED,n_jobs=1)
 return SVC(C=p['C'],kernel='linear' if kind=='svm_linear' else 'rbf',gamma=p.get('gamma','scale'),class_weight=cw,decision_function_shape='ovr',probability=False,random_state=SEED)


def configs(kind,branch):
 if kind=='dummy':return [{'k':'all'}]
 if kind in ['lr','svm_linear']:
  base=[dict(C=c,class_weight=w) for c,w in itertools.product([.001,.01,.1,1,10,100],[None,'balanced'])]
 elif kind=='xgb':
  base=[dict(depth=d,rate=r,reg_lambda=l,class_weight=w) for d,r,l,w in itertools.product([2,3],[.05],[1,10,50],[None,'balanced'])]
 elif kind in ['tree','rf']:
  base=[dict(depth=d,leaf=l,class_weight=w) for d,l,w in itertools.product([2,4,6],[3,8],[None,'balanced'])]
 else:base=[dict(C=c,gamma=g,class_weight=w) for c,g,w in itertools.product([.1,1,10],['scale',.001],[None,'balanced'])]
 # Full Cartesian product: 12 model settings x four k values for KBest.
 return [dict(p,k=k) for p in base for k in ([5,10,20,50] if branch=='kbest' else ['all'])]


def fit_model(m,z,y,p):
 if isinstance(m,XGBClassifier):
  w=compute_sample_weight('balanced',y) if p.get('class_weight')=='balanced' else None
  return m.fit(z,y,sample_weight=w)
 return m.fit(z,y)


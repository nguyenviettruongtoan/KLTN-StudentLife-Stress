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
PARAMS={
 'tree':dict(max_depth=4,min_samples_leaf=3,class_weight='balanced',random_state=42),
 'rf':dict(n_estimators=200,max_depth=4,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=42,n_jobs=1),
 'svm':dict(C=1.,kernel='rbf',gamma='scale',class_weight='balanced',probability=False,decision_function_shape='ovr',random_state=42),
 'xgb':dict(n_estimators=150,max_depth=2,learning_rate=.05,min_child_weight=3,reg_lambda=10.,subsample=1.,colsample_bytree=1.,objective='multi:softprob',num_class=3,eval_metric='mlogloss',tree_method='hist',n_jobs=1,random_state=42)}
def model(name):
 if name=='xgb':
  from xgboost import XGBClassifier
  return XGBClassifier(**PARAMS[name])
 return {'tree':DecisionTreeClassifier,'rf':RandomForestClassifier,'svm':SVC}[name](**PARAMS[name])


def fit(m,name,X,y):
 if name=='xgb':m.fit(X,y,sample_weight=compute_sample_weight('balanced',y))
 else:m.fit(X,y)
 return m


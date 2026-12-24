"""Train-fold-only preprocessing, preserving Week4 and Week5/V2 policies."""
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler, OneHotEncoder
from sklearn.feature_selection import VarianceThreshold, f_classif
def make_preprocessor(X):
 # Fit all data-dependent choices exclusively inside training / inner CV.
 num=X.select_dtypes(include=np.number).columns.tolist();cat=[c for c in X if c not in num]
 numeric=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',RobustScaler())])
 categorical=Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='MISSING')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
 return ColumnTransformer([('num',numeric,num),('cat',categorical,cat)],verbose_feature_names_out=True)

def transform(X,y,a,b,scaler="robust"):
 xa=X.iloc[a];xb=X.iloc[b];keep=xa.columns[xa.notna().any()];xa=xa[keep];xb=xb[keep]
 num=xa.select_dtypes(include=np.number).columns.tolist();cat=[c for c in xa if c not in num]
 pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',RobustScaler() if scaler=='robust' else StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='MISSING')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])
 za=pre.fit_transform(xa);zb=pre.transform(xb);v=VarianceThreshold();za=v.fit_transform(za);zb=v.transform(zb)
 names=pre.get_feature_names_out()[v.get_support()]
 assert np.isfinite(za).all() and np.isfinite(zb).all()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning);scores=f_classif(za,y[a])[0]
 scores=np.nan_to_num(scores,nan=-np.inf,posinf=np.finfo(float).max)
 return za,zb,names,scores,{'columns':list(keep),'pre':pre,'variance':v}

def feature_map(bundle,names):
 pre=bundle['pre'];mapping={}
 for name,trans,cols in pre.transformers_:
  if name=='num' and len(cols):
   for feature in trans.get_feature_names_out(cols):
    raw=feature[len('missingindicator_'):] if feature.startswith('missingindicator_') else feature
    mapping['num__'+feature]=raw
  if name=='cat' and len(cols):
   encoder=trans.named_steps['encode'];encoded=encoder.get_feature_names_out(cols);i=0
   for col,cats in zip(cols,encoder.categories_):
    for _ in cats:mapping['cat__'+encoded[i]]=col;i+=1
 return [dict(encoded_feature=str(n),raw_feature=mapping.get(str(n),'UNRESOLVED')) for n in names]


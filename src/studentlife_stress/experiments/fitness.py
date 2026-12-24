"""Feature-selection fitness only receives prepared INNER folds."""
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,f1_score
from studentlife_stress.optimization.toa import decode
from studentlife_stress.features.grouped import columns
from studentlife_stress.models.compact import model,fit
from studentlife_stress.models import baselines as c
class Fitness:
 def __init__(self,data,name):
  if not data or any(d.get('scope') != 'inner' for d in data):
   raise ValueError('Fitness accepts inner-fold data only')
  self.data=data;self.name=name;self.cache={};self.hits=0;self.fits=0;self.requests=0
 def score(self,masks,key):
  self.requests+=1
  if key in self.cache:self.hits+=1;return self.cache[key]
  if any(not m.any() for m in masks):r=dict(loss=2.,f1=0.,fold_f1=[],selected=0)
  else:
   scores=[]
   for d,m in zip(self.data,masks):
    a,b,_=columns(d,m);clf=fit(model(self.name),self.name,a,d['ya']);self.fits+=1
    p=clf.predict(b);scores.append(float(precision_recall_fscore_support(d['yb'],p,labels=[0,1,2],average='macro',zero_division=0)[2]))
   k=int(masks[0].sum());r=dict(loss=float(1-np.mean(scores)+.01*k/len(masks[0])),f1=float(np.mean(scores)),fold_f1=scores,selected=k)
  self.cache[key]=r;return r
 def __call__(self,x):
  mask=decode(x);return self.score([mask]*len(self.data),np.packbits(mask).tobytes().hex())['loss']
 def record(self,mask):return self.score([mask]*len(self.data),np.packbits(mask).tobytes().hex())

class FullFitness(Fitness):
 def __init__(self,data,name,params):super().__init__(data,name);self.params=params
 def score(self,masks,key):
  self.requests+=1
  if key in self.cache:self.hits+=1;return self.cache[key]
  if any(not mask.any() for mask in masks):r=dict(loss=2.,f1=0.,fold_f1=[],selected=0)
  else:
   scores=[]
   for data,mask in zip(self.data,masks):
    a,b,_=columns(data,mask);model=c.fit_model(c.estimator(self.name,self.params),a,data['ya'],self.params);self.fits+=1
    scores.append(float(f1_score(data['yb'],model.predict(b),labels=[0,1,2],average='macro',zero_division=0)))
   k=int(masks[0].sum());r=dict(loss=float(1-np.mean(scores)+.01*k/len(masks[0])),f1=float(np.mean(scores)),fold_f1=scores,selected=k)
  self.cache[key]=r;return r


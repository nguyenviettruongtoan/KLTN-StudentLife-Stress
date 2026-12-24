"""Week4 label/window protocol, preserved from notebook cell 19."""
import pandas as pd
from .aggregation import HISTORY,HORIZON,MIN_LABEL_DAYS,MIN_LABEL_SPAN,MIN_HISTORY_DAYS

def make_samples(daily,stress,horizon=HORIZON,min_days=MIN_LABEL_DAYS,min_span=MIN_LABEL_SPAN):
 frames=[];sday=stress.groupby(['uid','day']).severity.median().rename('severity').reset_index()
 sday['day']=sday.day.dt.tz_localize(None)
 # A day is elevated when median remapped severity >=3 (Definitely stressed / Stressed out).
 for uid,g in daily.groupby('uid'):
  g=g.set_index('day').drop(columns='uid').sort_index();sd=sday[sday.uid==uid].set_index('day').severity
  if sd.empty:continue
  # Fixed Monday anchors; full 7-day history before t, labels [t,t+horizon).
  lo=max(g.index.min()+pd.Timedelta(days=HISTORY),sd.index.min());hi=min(g.index.max()+pd.Timedelta(days=1),sd.index.max()+pd.Timedelta(days=1))-pd.Timedelta(days=horizon)
  if hi<lo:continue
  for t in pd.date_range(lo,hi,freq='W-MON'):
   future=sd[(sd.index>=t)&(sd.index<t+pd.Timedelta(days=horizon))]
   hist=g.reindex(pd.date_range(t-pd.Timedelta(days=HISTORY),periods=HISTORY))
   # Dynamic sensor/EMA/history, not deadlines alone, must be observed on >=4 days.
   coverage_cols=[c for c in hist if not c.startswith('education__')]
   n_hist=int(hist[coverage_cols].notna().any(axis=1).sum())
   span=(future.index.max()-future.index.min()).days if len(future) else 0
   if len(future)<min_days or span<min_span or n_hist<MIN_HISTORY_DAYS:continue
   ratio=float((future>=3).mean());label='high' if ratio>=.5 else ('low' if ratio<=.2 else 'medium')
   row={'uid':uid,'anchor':t,'history_start':t-pd.Timedelta(days=HISTORY),'label_end':t+pd.Timedelta(days=horizon),'label':label,'label_observed_days':len(future),'label_span_days':span,'label_elevated_ratio':ratio,'history_observed_days':n_hist}
   for c in hist:
    row[c+'__7d_mean']=hist[c].mean();row[c+'__7d_std']=hist[c].std();row[c+'__7d_observed_days']=int(hist[c].notna().sum())
   row['anchor_month']=str(t.month);frames.append(row)
 return pd.DataFrame(frames)


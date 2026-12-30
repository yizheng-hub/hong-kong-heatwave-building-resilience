from pathlib import Path
import pandas as pd,numpy as np
ROOT = Path(__file__).resolve().parents[2]
P = ROOT / 'result/analysis/screening'
P.mkdir(parents=True, exist_ok=True)
s=pd.read_csv(ROOT/'result/figure_source_data/design_stages.csv').fillna({'arm':'-'})
out=[];sets=[];info=[]
for dom,g in s.groupby('domain'):
 def mat(k):return g.pivot(index=['pid','floor','slot','arm'],columns='event',values=k)
 x=mat('four_local').dropna()
 assert x.shape==((313 if dom=='R' else 68),8)
 def m(k):return mat(k).loc[x.index]
 w=m('hh' if dom=='R' else 'area')
 assert (w.nunique(axis=1)==1).all().all() and w.min().min()>0
 w=w.iloc[:,0];print(dom,w.sum(),w.groupby(level=0).sum()/w.sum())
 raw=dict(N=m('B'),C=m('B')+m('dB'),O=m('DH32'),R=m('S'))
 hours=[m('H'),m('H'),m('Hocc'),m('hR')]
 norm={k:v/h for (k,v),h in zip(raw.items(),hours)}
 assert np.allclose(x,sum(m(k) for k in raw)/4)
 for k in raw:assert np.allclose(m(k),1/(1+norm[k]))
 def select(v,b):
  v=v.round(10);tot=w.groupby(v).sum().sort_index(ascending=False)
  t=tot.index[np.searchsorted(tot.cumsum(),w.sum()*b)]
  z=(v>t).astype(float)+(v==t)*((b*w.sum()-w[v>t].sum())/w[v==t].sum())
  assert np.isclose((w*z).sum()/w.sum(),b) and z.min()>-1e-9 and z.max()<1+1e-9
  return z
 for e in x:
  def med(v):return v.drop(columns=e).median(axis=1)
  v=-med(x)
  ranks=dict(BERI=v,size=w,history=med(raw['O']),hist_total=med(raw['O'])*w,random=w*0)
  group=raw['O'].drop(columns=e).groupby(level=[0,1]).apply(lambda t:np.median(t.to_numpy()))
  ranks['use_floor']=pd.Series([group[i[:2]] for i in x.index],index=x.index)
  for k in raw:ranks[k]=med(norm[k])
  for b in [.05,.1,.2,.3]:
   for method,r in ranks.items():
    z=select(r,b)
    if method=='BERI' and b==.1:
     for pid,f in ((w*z).groupby(level=0).sum()/(w.sum()*b)).items():sets.append([dom,e,pid,f])
    for metric,d in [('integral',raw),('per_hour',norm)]:
     a=[]
     for k,h in d.items():
      y=w*h[e];assert y.sum()>0
      a.append((z*y).sum()/y.sum())
     out.append([dom,e,b,method,metric,*a,np.mean(a)])
  for pid,h in w.groupby(level=0):info.append([dom,e,pid,len(h),h.sum()])
df=pd.DataFrame(out,columns=['domain','event','budget','method','metric','N','C','O','R','mean4'])
df.to_csv(P/'folds.csv',index=False)
pd.DataFrame(sets,columns=['domain','event','pid','fraction']).to_csv(P/'mix.csv',index=False)
pd.DataFrame(info,columns=['domain','event','pid','n','weight']).to_csv(P/'sample.csv',index=False)
a=df.groupby(['domain','metric','budget','method'])[['N','C','O','R','mean4']].mean()*100
a.to_csv(P/'summary_pct.csv')
print(a.reset_index().query('budget==0.1').round(2).to_string(index=False))
print(a.reset_index().query("method=='BERI' and metric=='integral'").round(2))

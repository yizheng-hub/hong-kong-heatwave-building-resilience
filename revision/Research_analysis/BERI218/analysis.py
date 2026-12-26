from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent;D=P.parents[1]/'Source_data/Figure_source_data'
s=pd.read_csv(D/'stages207.csv').fillna({'arm':'-'})
k=['pid','floor','slot','arm'];cols=list('NCOR')
s=s.dropna(subset=['four_local']).copy()
s['BERI']=s.four_local
assert not s.duplicated(k+['event']).any()
a=(pd.read_parquet(D/'stock85.parquet').dropna(subset=['BERI']) if (D/'stock85.parquet').exists()
   else pd.read_csv(D/'scores.csv.gz',float_precision='round_trip'))
assert len(a)==215610
for t in [s,a]:
 t['min']=t[cols].min(axis=1); t['weak']=t[cols].idxmin(axis=1)
 assert np.allclose(t.BERI,t[cols].mean(axis=1))
 t['geo']=np.exp(np.log(t[cols]).mean(axis=1))
 t['harm']=1/(1/t[cols]).mean(axis=1)
 t['weak2']=(t[cols]<=.5).sum(axis=1)
for c,num,h in zip(cols,[s.B,s.B+s.dB,s.DH32,s.S],[s.H,s.H,s.Hocc,s.hR]):
 assert np.allclose(1/(1+num/h),s[c])
def tail(x,f=.1):
 x=np.round(np.array(x),10);n=int(np.ceil(len(x)*f));q=np.sort(x)[n-1]
 return (x<q)+1.*(x==q)*(n-(x<q).sum())/(x==q).sum()
dis=[];comp=[];st=[];recur=[];compare=[]
def diag(label,g):
 x=g.BERI.round(10);u=x.value_counts();q=np.sort(x)[int(np.ceil(len(x)*.1))-1]
 dis.append([label,len(x),len(u),x.round(3).nunique(),x.round(2).nunique(),u.max(),(u*(u-1)).sum()/len(x)/(len(x)-1),q,(x<q).sum(),(x==q).sum(),*x.quantile([.1,.5,.9])])
 for cut in [.4,.5,.6]:
  for one in [False,True]:
   j=(g['min']<=cut) if not one else ((g[cols]<=cut).sum(axis=1)==1)
   y=g[j]
   comp.append([label,cut,one,len(y),sum(y.BERI>=.75),sum(y.BERI>=.8),sum(y.BERI>=g.BERI.median()),tail(g.BERI)[j].sum(),(y.BERI-y['min']).median(),y.BERI.max(),*[sum(y.weak==c) for c in cols]])
for l,g in [('stock',a),*a.groupby('use')]:diag(l,g)
for d,g in s.groupby('domain'):
 p=g.pivot(index=k,columns='event',values='BERI').dropna()
 assert p.shape==((313 if d=='R' else 64),8)
 def wide(c):return g.pivot(index=k,columns='event',values=c).loc[p.index]
 diag(d+'commonMedian',pd.DataFrame({c:wide(c).median(axis=1) for c in cols+['BERI','min','geo','harm']}).assign(weak=lambda x:x[cols].idxmin(axis=1)))
 for e,v in g.groupby('event'):
  diag(d+str(e),v)
  for m in ['BERI','geo','harm','min']:
   z=tail(v[m]); j=(v['min']<=.5)
   compare.append([d,e,m,len(v),j.sum(),(z*j).sum(),z.sum(),z@tail(v.BERI)/z.sum(),v[m].corr(v.BERI,method='spearman'),(j&(v[m]>=.75)).sum()])
 for m in ['BERI','geo','harm','min']:
  h=wide(m)
  for e in h:
   y=h[e];x=h.drop(columns=e).median(axis=1);delta=(y-x).abs()
   st.append([d,e,m,x.round(10).corr(y.round(10),method='spearman'),delta.mean(),delta.median(),delta.quantile(.9),(delta>.1).mean(),*[tail(x,f)@tail(y,f)/tail(x,f).sum() for f in [.1,.2]]])
 wide_min=wide("min")
 r=np.array([tail(p[e]) for e in p]).sum(axis=0)
 for i in range(len(p)):
  recur.append([d,*p.index[i],r[i],p.iloc[i].median(),p.iloc[i].max()-p.iloc[i].min(),np.sum(wide_min.iloc[i]<=.5)])
def save(name,rows,names):pd.DataFrame(rows,columns=names.split()).to_csv(P/(name+'.csv'),index=False)
save('discrimination',dis,'group n distinct d3 d2 maxTie pairTie threshold below tied p10 p50 p90')
save('compensation',[r for r in comp if 'Median' not in r[0]],'group threshold single n ge75 ge80 upperHalf bottom10 medianGap maxScore N C O R')
save('stability',st,'domain event rule rho MAE medianAE p90AE above10 overlap10 overlap20')
save('rules',compare,'domain event rule n weak flagged selected agreement rho ge75')
save('recurrence',recur,'domain pid floor slot arm timesLow median range timesWeak')

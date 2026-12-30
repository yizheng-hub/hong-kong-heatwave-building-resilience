from pathlib import Path
import csv
ROOT = Path(__file__).resolve().parents[2]
P = ROOT / 'result/analysis/beri'
P.mkdir(parents=True, exist_ok=True)
import pandas as pd,numpy as np
s=pd.read_csv(ROOT/'result/figure_source_data/design_stages.csv').fillna({'arm':'-'}).dropna(subset=['four_local']).copy()
cols=list('NCOR');k=['pid','floor','slot','arm']
assert np.allclose(s.four_local,s[cols].mean(axis=1))
s['weak']=s[cols].idxmin(axis=1)
t11=[['Sector','Lowest share','Selected','Overlap (%)','Adjusted overlap (%)','All eight']]
t12=[['Sector','Stage limit (n)','≥ 0.70','≥ 0.75','≥ 0.80','≥ 0.85']]
for domain in ['R','B']:
 label='Housing' if domain=='R' else 'Commercial'
 g=s[s.domain==domain]
 p=g.pivot(index=k,columns='event',values='four_local').dropna()
 w=g.pivot(index=k,columns='event',values='weak').loc[p.index]
 print(domain,p.shape,len(g))
 for frac in [.05,.1,.15,.2]:
  n=int(np.ceil(len(p)*frac))
  def tail(v):
   v=v.round(10);q=v.nsmallest(n).max()
   assert (v<=q).sum()==n,(q,n)
   return v<=q
  y=p.apply(tail)
  x=pd.DataFrame({e:tail(p.drop(columns=e).median(axis=1)) for e in p})
  z=(x&y).sum()/n;sel=y.all(axis=1)
  mu=z.mean()
  t11.append([label,f'{frac:.0%}',str(n),f'{mu:.1%}'[:-1],f'{(mu-n/len(p))/(1-n/len(p)):.1%}'[:-1],str(sel.sum())])
  if domain=='R':
   gap=g.assign(diff=np.diff(np.sort(g[cols].values)[:,:2],axis=1).ravel()).pivot(index=k,columns='event',values='diff').loc[p.index]
   for eps in [0,.025,.05]:
    a=w.where(gap>eps)[sel]
    print(frac,eps,len(a),(a.eq('C').any(axis=1)&a.eq('O').any(axis=1)).sum())
 for v in [.4,.5,.6]:
  a=g[g[cols].min(axis=1)<=v]
  t12.append([label,f'{v:.2f} ({len(a)})']+[f'{(a.four_local>=u).sum()} ({(a.four_local>=u).mean()*100:.1f})' for u in [.70,.75,.8,.85]])
for name,rows in [('S11',t11),('S12',t12)]:
 with (P/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)

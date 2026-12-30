import pandas as pd,numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
P = ROOT / 'result/analysis/screening'
P.mkdir(parents=True, exist_ok=True)
f=pd.read_csv(P/'folds.csv')
d=pd.read_csv(ROOT/'result/figure_source_data/design_stages.csv').fillna({'arm':'-'})
for dom,g in d.groupby('domain'):
 j=['pid','floor','slot','arm']
 g=g.dropna(subset=['four_local']);g=g[g.groupby(j).event.transform('size')==8]
 w='hh' if dom=='R' else 'area'
 print(dom,g.loc[g.event==49].nlargest(2,w)[['pid','floor','slot',w]])
 for e in g.event.unique():
  a=g[g.event==e].set_index(j).copy()
  a['BERI']=1-g[g.event!=e].groupby(j).four_local.median()
  a['size']=a[w]
  a['history']=g[g.event!=e].groupby(j).DH32.median()
  training=g[g.event!=e].groupby(['pid','floor']).DH32.median()
  a['use_floor']=[training[i[:2]] for i in a.index]
  for k in ['BERI','size','history','use_floor']:
   t=a.groupby(a[k].round(10)).apply(lambda x:pd.Series({'weight':x[w].sum(),'heat':(x[w]*x.DH32).sum()}),include_groups=False).sort_index(ascending=False)
   q=f.query("event==@e and method==@k and domain==@dom and metric=='integral'")
   c=np.interp(q.budget,np.r_[0,t.weight.cumsum()/t.weight.sum()],np.r_[0,t.heat.cumsum()/t.heat.sum()])
   assert np.allclose(c,q.O)
print('256 OK')

from aggregation import *
records=[]
for dom,g in s.groupby('domain'):
 print(dom,g.groupby('event').size().tolist())
 j=g[g['min']<=.5];print(j.groupby('weak').size(),j[j.BERI>=.75].groupby('pid').size())
 print('max',j.loc[j.BERI.idxmax(),['pid','event',*cols,'BERI']])
 x=g.pivot(index=k,columns='event',values='BERI').dropna()
 w=g.pivot(index=k,columns='event',values='min').loc[x.index]
 for e in x:
  v=x.drop(columns=e).median(axis=1)
  low=np.argsort(v.to_numpy())[:int(np.ceil(len(v)*.1))]
  y=x[e];t=np.argsort(y.to_numpy())[:len(low)]
  r=pd.read_csv(P/'stability.csv').query("domain==@dom and event==@e and rule=='BERI'").iloc[0]
  assert np.isclose(len(set(t)&set(low))/len(t),r.overlap10)
  assert np.isclose(np.corrcoef(v.round(10).rank(),y.round(10).rank())[0,1],r.rho)
 for threshold in [.4,.5,.6]:
  count=(w<=threshold).sum(axis=1)
  for n in [1,2,4]:
   h=count>=n;med=x.median(axis=1)
   records.append([dom,threshold,n,h.sum(),(h&(med>=.75)).sum(),tail(med)[h].sum()])
 print('max range',x.max(axis=1).sub(x.min(axis=1)).max())
print(a[a['min']<=.5].groupby('use').size());print(a.groupby('use').size())
print('BERI, stage',a.loc[(a['min']<=.5)&(a.BERI>=.75),['BERI','O','use']].describe())
print('tie based on exact',a.BERI.value_counts().iloc[0])
print('raw min stage checked',np.max(abs(1/(1+a.DH32/a.Hocc_O)-a.O)))
print(pd.DataFrame(records))
save('recurring_weakness',records,'domain cutoff minEvents n medianGe75 bottom10')

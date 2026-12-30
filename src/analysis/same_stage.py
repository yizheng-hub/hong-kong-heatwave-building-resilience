from aggregation import *
rows=[]
for dom,g in s.groupby('domain'):
 x=g.pivot(index=k,columns='event',values='BERI').dropna()
 z=pd.DataFrame({c:(g.pivot(index=k,columns='event',values=c).loc[x.index]<=.5).sum(axis=1) for c in cols})
 z['median']=x.median(axis=1);z['low']=tail(z['median']);z['domain']=dom
 for c in cols:
  y=z[z[c]>=2]
  print(dom,c,len(y),y.low.sum(),(y['median']>=.75).sum())
 rows.append(z.reset_index())
pd.concat(rows).to_csv(P/'by_stage.csv',index=False)

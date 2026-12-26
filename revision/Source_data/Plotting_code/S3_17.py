from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
Path('Rendered').mkdir(exist_ok=True)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,numpy as np,pandas as pd
from pathlib import Path
D=Path('Figure_source_data')
def get(n):return pd.read_csv(D/(n+'.csv'))
mpl.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'axes.axisbelow':True})
b,r,g,p='#5798CE','#EB7455','#79B385','#956BAD'
def fig(labels,h=3.48):
 global f,ax
 f,ax=plt.subplots(1,len(labels),figsize=(11,h),layout='constrained',squeeze=False)
 ax=ax[0]
 for j,(a,t) in enumerate(zip(ax,labels)):
  a.set_title('('+chr(97+j)+') '+t,weight='bold',loc='left',pad=9,fontsize=14);a.grid(axis='y',color='#EBEBEB')
 return ax
def save(i):
 for e in ['png','pdf']:f.savefig('Rendered/S'+str(i)+'.'+e,dpi=330,bbox_inches='tight')
 plt.close(f)
def yrs(a):a.set_xticks(range(8),['05','09','12','14','17','18','22','23']);a.set_xlabel('Heatwave year (20xx)')
def leg(a):a.legend(frameon=False,fontsize=11,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.27))
def pair(a,y,z,t,u):
 x=np.arange(len(y));a.bar(x-.19,y,.38,color=b,label=t);a.bar(x+.19,z,.38,color=r,label=u);leg(a)
def lines(a,y,z,t,u):
 a.plot(np.arange(len(y)),y,'o-',color=b,label=t);a.plot(np.arange(len(z)),z,'s--',color=r,label=u);leg(a)
v=get('coverage')
a,c=fig(['End uses in eligible designs','Monthly share of annual electricity'])
a.stackplot(v.month,v.cooling_el,v.total_el-v.cooling_el,colors=[b,'#D6DDE4'],labels=['Cooling','Other']);a.set_ylabel('Electricity (GWh)');leg(a)
for k,t,col,m in [('qualified_share','Model',b,'o-'),('anchor_share','Domestic sales',r,'s--')]:c.plot(v.month,100*v[k],m,color=col,label=t)
c.set_ylabel('Annual share (%)');leg(c)
for j in ax:j.set_xticks(range(1,13),list('JFMAMJJASOND'))
save(3)
s=get('stages207')
for a,dom,n in zip(fig(['Residential designs','Commercial designs']),['R','B'],[480,170]):
 v=s[s.domain==dom].groupby('event');pair(a,v.C.count()/n*100,v.four_local.count()/n*100,'Reduced capacity','All four stages');yrs(a);a.set_ylabel('Eligible designs (%)');a.set_ylim(0,105)
save(4)
v=get('windows').query("domain!='HK'").copy()
np.testing.assert_allclose(v.Kh_person,v.person_Kh/v['pop'])
for a,k,title in zip(fig(['Electricity intensity','Mean residential heat exposure','Total residential heat exposure']),['kWh_m2','Kh_person','person_Kh'],['kWh/m²','K·h per resident','Million person·K·h']):
 z=v.pivot(index='domain',columns='high',values=k)/(1e6 if k=='person_Kh' else 1)
 pair(a,z[False],z[True],'All','Higher support');a.set_xticks(range(3),['Ho Man Tin','Mong Kok','Tsim Sha Tsui'],fontsize=10);a.set_ylabel(title)
save(5)
v=get('types').query("event!='median8' and domain=='R' and wt=='hh'")
names=['Tong lau','Private high-rise','Public rental','Subsidised sale','Village house']
for a,k in zip(fig(['Reduced capacity','Outage protection'],4),['C','O']):
 z=v[v.metric==k].pivot(index='event',columns='pid',values='available')
 for j,col in enumerate(z):a.plot(range(8),z[col],marker='os^Dv'[j],c=[b,r,g,p,'#707070'][j],label=names[j])
 yrs(a);a.set_ylabel('Household-weighted score');leg(a)
save(6)
v=s.query('event==85').dropna(subset=['four_local'])
for a,dom in zip(fig(['Residential designs (n = 480)','Commercial designs (n = 159)']),['R','B']):
 for k,col in zip(['N','C','O','R','four_local'],[b,r,g,p,'#424242']):
  z=v[v.domain==dom][k].sort_values();a.step(z,np.arange(1,len(z)+1)/len(z),color=col,label=k if k!='four_local' else 'BERI',lw=1.8,where='post')
 a.set(xlim=(0,1.01),xlabel='Score',ylabel='Cumulative fraction');a.legend(frameon=False,loc='upper left',ncol=2,fontsize=11)
save(7)
for a,(pid,z) in zip(fig(['Restaurant','Retail']),get('types').query("domain=='B' and metric=='BERI' and wt=='area' and event!='median8' and pid in ['com_restaurant','com_retail']").groupby('pid')):
 a.fill_between(range(8),z.lower,z.upper,color='#CFDFEF',label='Full-area bounds');a.plot(range(8),z.available,'o',color=r,label='Available designs');yrs(a);a.set(ylabel='Area-weighted BERI',ylim=(.4,1.02));leg(a)
save(8)
v=get('peaks').query("domain=='fixed'")
for a,k,unit in zip(fig(['Peak demand at rated capacity','Peak demand at 70% capacity']),['N','C'],['GW','GW']):
 pair(a,v[v.step==15][k]/1000,v[v.step==60][k]/1000,'15 min','Hourly');yrs(a);a.set_ylabel(unit)
save(9)
v=v[v.step==15]
for a,k,t in zip(fig(['Change at the rated peak','Difference of separate peaks','Largest simultaneous difference']),['delta_at_N','independent','max_sync'],[b,p,r]):
 a.bar(range(8),v[k],color=t);a.axhline(0,color='black',lw=.8);yrs(a);a.set_ylabel('Power difference (MW)')
save(10)
v=get('demand207_service');v['extra']=(v.B70-v.B)/v.H;v['share']=100*v.hit/v.H
for a,dom in zip(fig(['Residential designs','Commercial designs']),['res','com']):
 z=v[v.sector==dom];a.scatter(z.share,z.extra,s=11,color=b if dom=='res' else r,alpha=.60,lw=0,rasterized=True);a.set(xlabel='Requested hours at or above 70% of rating (%)',ylabel='Additional departure (K)')
save(11)
v=get('mass');v['pid']=v.id.str.split('__').str[0]
for a,k in zip(fig(['Outage overheating','Restored service deficit','Additional outage burden'],4.1),['delta_Kh','delta_S','delta_D']):
 z=v.pivot(index='event',columns='pid',values=k)
 for j,col in enumerate(z):a.plot(range(3),z[col],marker='os^Dv'[j],c=[b,r,g,p,'#707070'][j],label=names[j])
 a.axhline(0,c='black',lw=.7);a.set_xticks(range(3),[2018,2022,2023]);a.set_ylabel('Paired change (K·h)')
f.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False,fontsize=11)
plt.close(f)
v=get('holdout')
# Figure S14 is generated with the other cross-event analyses in Service_sensitivity/plot.py.
for a,dom in zip(fig(['Residential designs','Commercial designs']),['R','B']):
 z=v[v.domain==dom];lines(a,z.CO,z.CR,'C versus O','C versus R');yrs(a);a.set_ylim(min(0,z.CO.min(),z.CR.min()),1.05);a.set_ylabel('Spearman correlation')
save(13)
v=get('variants').query("scheme=='common8'")
for a,dom in zip(fig(['Residential designs','Commercial designs']),['R','B']):
 z=v[(v.domain==dom)&v.method.str.match('w[0-9]')];assert len(z)==64
 a.scatter(z.rho,z.bottom,alpha=.7,color=b if dom=='R' else r,s=40,edgecolors='white',lw=.4);a.set(xlabel='Rank correlation with equal weights',ylabel='Lowest-tenth overlap',ylim=(0,1.06))
save(15)
v=get('capture')
for i,purpose,method,comp in [(16,'equal','history','Other events’ DH32'),(17,'total','hist_total','Other events’ burden')]:
 for a,dom in zip(fig(['Residential designs','Commercial designs']),['R','B']):
  z=v[(v.purpose==purpose)&(v.domain==dom)].pivot(index='event',columns='method',values='capture')
  pair(a,z.BERI*100,z[method]*100,'BERI',comp);yrs(a);a.set_ylabel('Held-out burden captured (%)');a.set_ylim(0,100)
  print(i,dom,z.mean())
 save(i)


import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcdefaults()
mpl.rcParams.update({'font.family':'Times New Roman','font.size':13,'pdf.fonttype':42})
v=pd.read_csv('Figure_source_data/mass.csv')
np.testing.assert_allclose(v.delta_net,v.delta_S-v.delta_S0,atol=1e-9)
print(v[['delta_S','delta_S0']].describe(),((v.delta_S<0)&(v.delta_net>0)).sum())
f,axs=plt.subplots(1,3,figsize=(11,4),sharex=True,sharey=True)
f.subplots_adjust(left=.083,right=.985,bottom=.325,top=.87,wspace=.12)
for j,(a,(k,q)) in enumerate(zip(axs,v.groupby('event'))):
 x=np.array([-.09,.02]);a.fill_between(x,x,.02,color='#FCF0EA');a.plot(x,x,'--',c='#888888',lw=1)
 a.axhline(0,c='#BBBBBB',lw=.8);a.axvline(0,c='#BBBBBB',lw=.8)
 a.set(xlim=x,ylim=x,xticks=[-.08,-.04,0],yticks=[-.08,-.04,0]);a.set_title('('+chr(97+j)+') '+str([2018,2022,2023][j]),loc='left',weight='bold')
 for i,(n,z) in enumerate(q.sort_values('id').iterrows()):
  a.scatter(z.delta_S0,z.delta_S,c=['#559AD2','#F37153','#8652A3','#75B997','#666666'][i],s=70,marker='os^Dv'[i],edgecolors='white',lw=.6,zorder=4,label=['Tong lau','Private high-rise','Public rental','Subsidised sale','Village house'][i])
 a.set_aspect('equal')
axs[0].set_ylabel('Change after restoration (K·h)')
f.text(.53,.16,'Change under uninterrupted supply (K·h)',ha='center',size=14)
f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=5,fontsize=12)
for ext in ['png','pdf']:f.savefig('Rendered/S12.'+ext,dpi=350,bbox_inches='tight')

"""Reproduce Fig. 3 from aggregate household and meter comparisons."""
from pathlib import Path
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / 'output/figures/beri'
out.mkdir(parents=True, exist_ok=True)
D = root / 'result/figure_source_data'
ink = '#202020'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.axisbelow':True,'legend.frameon':False})
def save(f,j):
 for ext in ['pdf','png']:f.savefig(out/('Fig'+str(j)+'.'+ext),dpi=460,bbox_inches='tight',pad_inches=.12)
 plt.close(f)
def get(n):return pd.read_csv(D/(n+'.csv'),dtype={'event':str})
teal,purple,light_teal='#4B98A7','#9375AC','#7CBBC1'
f=plt.figure(figsize=(10,5.8))
a,b,h=[f.add_axes(r) for r in [[.075,.56,.525,.36],[.075,.088,.525,.34],[.704,.088,.29,.832]]]
for ax,t in zip([a,b,h],['(a) Monthly residential demand','(b) Public rental housing','(c) Hourly CVRMSE (%)']):
 ax.set_title(t,loc='left',size=14,pad=7);ax.grid(axis='y',color='#eeeeee')
z=get('monthly_shares')
for c,l,k,m in [(teal,'Middle floors','qualified_share','o-'),(purple,'Hong Kong','anchor_share','s--')]:a.plot(z.month,z[k]*100,m,color=c,label=l,lw=2,ms=5)
a.set(xticks=range(1,13),xticklabels=list('JFMAMJJASOND'),ylabel='Annual share (%)',ylim=(0,20));a.legend(ncol=2,columnspacing=.5,handlelength=1.4,loc='upper center',fontsize=11)
t=get('seasonal_households').set_index('season').loc[['summer','winter']]

for i,(total,cool) in enumerate([(9.87,9.87*.41),(t.lo_total.iloc[0],t.lo_cool.iloc[0]),(5.04,5.04*.05),(t.lo_total.iloc[1],t.lo_cool.iloc[1])]):
 x=[0,1,2.6,3.6][i];b.bar(x,total,.86,color='#E5E6EA');b.bar(x,cool,.86,color=light_teal)
 b.text(x,total+.2,f'{total:.2f}',ha='center',size=11);b.text(x,max(1,cool/2),f'{cool/total:.0%}',ha='center',size=11)
b.set(xticks=[0,1,2.6,3.6],xticklabels=['Field','Model']*2,ylim=(0,12.5),ylabel='kWh / household / day')
b.text(.5,11.5,'May–Oct',ha='center',size=11);b.text(3.1,6.65,'Nov–Apr',ha='center',size=11)
b.legend([b.patches[1],b.patches[0]],['Cooling','Other'],loc='upper right',fontsize=11)
s=get('hourly_errors')
for i,period in enumerate(['all','hot']):
 tmp=s[s.period==period].pivot(index='group',columns='model',values='CV').loc[['T34','T814','PS']]
 for j,row in enumerate(tmp.itertuples()):
  y=6.5-4*i-1.05*j
  h.barh(y,row.scaled,.65,color=[light_teal,'#B6A0D2'][i]);h.text(row.scaled+2,y,f'{row.scaled:.1f}',va='center',size=11)
  h.plot(row.same_weekhour,y,'D',color=ink,ms=5);h.text(row.same_weekhour-2.5,y,f'{row.same_weekhour:.1f}',ha='right',va='center',size=10)
 h.text(0,7.1-i*4,['All hours','Hot hours'][i],weight='bold')
h.set(xlim=(0,94),ylim=(-.2,7.62),yticks=[6.5,5.45,4.4,2.5,1.45,.4],yticklabels=['T3–4','T8–14','P–S']*2)
h.grid(False);h.plot(48,7.2,'D',color=ink,ms=5);h.text(52,7.1,'Weekly baseline',size=11)
save(f,3)

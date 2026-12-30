"""Rated and reduced cooling under matched weather."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, dates as md
P=Path(__file__).resolve().parents[1]
(P/'output/figures/beri').mkdir(parents=True, exist_ok=True)
D=P/'result/figure_source_data'
key=['event','pid','floor','slot','arm']
hours=pd.read_csv(D/'cooling_load_hours.csv')
s=pd.read_csv(D/'design_stages.csv').merge(hours,on=key,validate='1:1')
s=s[s.groupby(key[1:]).event.transform('size')==8].copy()
s['hit_pct']=100*s.hours_at_limit/s.H
s['extra']=s.dB/s.H
p=pd.read_csv(D/'event_demand.csv').sort_values('event')
y=pd.to_datetime(p.peak_time).dt.year.astype(str)
t=pd.read_csv(D/'power_2022.csv',index_col=0,parse_dates=True)
n=t.housing_rated+t.commercial_rated
c=t.housing_reduced+t.commercial_reduced
np.testing.assert_allclose([n.max(),c.max(),n.sum()/4,c.sum()/4],p.loc[y=='2022',['peak_MW','limited_peak_MW','total_MWh','limited_total_MWh']].values[0])
mpl.rcParams.update({'xtick.direction':'in','ytick.direction':'in','font.family':'Times New Roman','font.size':13,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':12})
housing,commercial,ink='#439CA5','#9276B6','#333333'
fig=plt.figure(figsize=(10.6,9.6),dpi=450)
g=fig.add_gridspec(4,2,height_ratios=[1.55,.91,1.50,1.96],hspace=.62,wspace=.30,left=.092,right=.98,bottom=.11,top=.954)
def panel(pos,title,ylabel):
 a=fig.add_subplot(pos)
 a.set_title(title,loc='left',fontsize=14,weight='bold',pad=7)
 a.set_ylabel(ylabel)
 a.grid(axis='y',color='#D9DDE0',lw=.6)
 return a
a=panel(g[0,:],'(a) Rated electricity demand, 19 July–2 August 2022','Power (GW)')
a.fill_between(t.index,0,t.housing_rated/1000,color=housing,alpha=.6,label='Housing')
a.fill_between(t.index,t.housing_rated/1000,n/1000,color=commercial,alpha=.52,label='Commercial')
a.plot(t.index,n/1000,color=ink,lw=1.1,label='Total')
a.plot(n.idxmax(),n.max()/1000,'o',color=ink,ms=5)
a.set_ylim(0,11.5);a.set_yticks(range(0,9,2))
a.legend(ncol=3,loc='upper right',borderaxespad=.02,borderpad=.1,columnspacing=1)
b=panel(g[1,:],'(b) Power difference at the same time (70% − rated)','ΔP (MW)')
delta=c-n
for m,col in [(delta>0,'#9763ab'),(delta<0,'#697886')]:
 b.fill_between(t.index,delta,0,where=m,interpolate=True,color=col)
b.set_yticks([-500,-250,0,250])
b.axhline(0,color='#666',lw=.5)
for ax in (a,b):
 ax.set_xlim(t.index[[0,-1]])
 ax.xaxis.set_major_locator(md.DayLocator(interval=2))
 ax.xaxis.set_major_formatter(md.DateFormatter('%d %b'))
 for d in pd.date_range(t.index[0],t.index[-1],freq='W-SUN'):ax.axvspan(d,d+pd.Timedelta('1d'),color='#AA9F84',alpha=.15,zorder=0,ymax=.70 if ax==a else 1)
x=np.arange(8)
a=panel(g[2,0],'(c) Cumulative electricity at rated capacity','Energy (TWh)')
bars=a.bar(x,p.total_MWh/1e6,color='#7BB6BA',width=.62)
a.set_ylim(0,2.6);a.set_yticks(np.arange(0,2.51,.5));a.bar_label(bars,fmt='%.2f',fontsize=10.5,padding=2)
b=panel(g[2,1],'(d) Maximum 15-min demand','Peak (GW)')
b.plot(x,p.peak_MW/1000,'o-',color=ink,label='Rated')
b.plot(x,p.limited_peak_MW/1000,'s--',color=commercial,mfc='white',label='70%')
b.legend(loc='lower right',ncol=2,columnspacing=.8)
b.set_ylim(6.36,7.80)

e=panel(g[3,0],'(e) Cooling output ≥70% of rated capacity','Requested time (%)')
f=panel(g[3,1],'(f) Increase in mean temperature excess','Mean change (K)')
for domain,col,marker,label in [('R',housing,'o','Housing'),('B',commercial,'D','Commercial')]:
 q=s[s.domain==domain]
 assert len(q)==8*(323 if domain=='R' else 170)
 av=q.groupby('event')[['hit_pct','extra']].mean()
 assert list(av.index)==list(p.event)
 for ax,key in [(e,'hit_pct'),(f,'extra')]:ax.plot(x,av[key],color=col,marker=marker,label=label,ms=5)
for pid,shade,mark,desc in [('res_old_lowrise_tenement','#C57487','^','Older tenements'),('res_private_highrise','#46494c','s','Private high-rises')]:
 av=s[s.pid==pid].groupby('event')[['hit_pct','extra']].mean()
 for ax,key in [(e,'hit_pct'),(f,'extra')]:ax.plot(x,av[key],color=shade,marker=mark,mfc='white',label=desc,ms=5,ls='--')

for ax in [a,b,e,f]:
 ax.set_xticks(x,y,rotation=0)
 ax.set_xlim(-.55,7.55)
 ax.tick_params(axis='x',labelsize=11.5)

e.set_ylim(-.72,33.6)
f.set_ylim(-.025,.677)
f.set_yticks([0,.2,.4,.6])
def legend(fig,axes,handles):
    fig.canvas.draw()
    bb=[ax.get_tightbbox(fig.canvas.get_renderer())for ax in axes]
    xy=fig.transFigure.inverted().transform(((min(q.x0 for q in bb)+max(q.x1 for q in bb))/2,min(q.y0 for q in bb)-6*fig.dpi/72))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=xy,borderaxespad=0,borderpad=0,ncol=len(handles),columnspacing=1.8,handlelength=1.4,handletextpad=.5)


legend(fig,[e,f],list(e.lines))
for suffix in ['png','pdf']:
 fig.savefig(P/'output/figures/beri'/('Fig8.'+suffix),dpi=fig.dpi,bbox_inches='tight',pad_inches=.07)

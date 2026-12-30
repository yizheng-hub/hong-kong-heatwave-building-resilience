"""Generate the supplementary plots. Use --published for the public data subset."""
from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parents[1])
Path('output/figures/beri').mkdir(parents=True, exist_ok=True)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt,numpy as np,pandas as pd
D=Path('result/figure_source_data')
def get(n):return pd.read_csv(D/(n+'.csv'))
mpl.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'axes.axisbelow':True})
b,r,g,p='#5798CE','#EB7455','#79B385','#956BAD'
panel_style={'font.family':'Times New Roman','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'xtick.direction':'in','ytick.direction':'in','axes.titlesize':12,'axes.titleweight':'bold','axes.titlelocation':'left','legend.frameon':False,'pdf.fonttype':42,'axes.axisbelow':True}
def legend(fig,axes,handles):
    fig.canvas.draw()
    bb=[ax.get_tightbbox(fig.canvas.get_renderer())for ax in axes]
    xy=fig.transFigure.inverted().transform(((min(q.x0 for q in bb)+max(q.x1 for q in bb))/2,min(q.y0 for q in bb)-6*fig.dpi/72))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=xy,borderaxespad=0,borderpad=0,ncol=len(handles),columnspacing=1.8,handlelength=1.4,handletextpad=.5)

blue,coral,vio='#548fca','#e57c61','#9465a8'
year=[2005,2009,2012,2014,2017,2018,2022,2023]

def save_panel(fig,number):
    for ext in ['png','pdf']:
        fig.savefig(f'output/figures/beri/S{number}.{ext}',bbox_inches='tight',pad_inches=.07,dpi=fig.dpi)
    plt.close(fig)

def draw_s8():
    with mpl.rc_context():
        mpl.rcParams.update(panel_style)
        vals=get('design_stages').query("pid in ['com_restaurant','com_retail']")
        fig,axs=plt.subplots(1,2,figsize=(9.7,3.6),dpi=415)
        fig.subplots_adjust(left=.076,right=.993,bottom=.21,top=.89,wspace=.16)
        for ax,(pid,uses),tt in zip(axs,vals.groupby('pid'),['(a) Restaurants','(b) Retail']):
            rows=[]
            for _,v in uses.groupby('event'):
                stages=v[list('NCOR')]
                bounds=[np.average(stages.fillna(k).mean(axis=1),weights=v.area) for k in (0,1)]
                complete=v.dropna(subset=['four_local'])
                mean=np.average(complete.four_local,weights=complete.area) if len(complete) else np.nan
                rows.append([*bounds,mean])
            g=pd.DataFrame(rows,columns=['lower','upper','available'])
            assert len(g)==8
            ax.set_title(tt)
            ax.set(xticks=np.arange(8),xticklabels=year,xlim=(-.56,7.56),ylim=(.5,1.028),yticks=np.arange(.5,1.01,.1))
            ax.bar(range(8),g.upper-g.lower,bottom=g.lower,width=.52,color='#adcee8')
            ax.scatter(range(8),g.available,c='#db7053',s=34,zorder=4,edgecolor='white',lw=.55)
            ax.grid(axis='y',lw=.55,color='.9')
        axs[0].set_ylabel('Area-weighted BERI')
        legend(fig,axs,[Patch(facecolor='#adcee8',label='Bounds for all floor area'),Line2D([],[],marker='o',ls='',color='#db7053',label='Mean for scored designs')])
        save_panel(fig,8)

def draw_s10():
    with mpl.rc_context():
        mpl.rcParams.update(panel_style)
        p=get('event_demand').merge(get('power_differences'),on='event',validate='1:1').sort_values('event')
        p['independent']=p.limited_peak_MW-p.peak_MW
        assert len(p)==8
        fig,axs=plt.subplots(1,3,figsize=(10.6,3.91),dpi=415)
        fig.subplots_adjust(left=.062,right=.992,bottom=.165,top=.895,wspace=.24)
        for j,(ax,t,col,co) in enumerate(zip(axs,['(a) At the rated peak','(b) Difference in peak demand','(c) Largest same-time increase'],['delta_at_N','independent','max_sync'],[blue,vio,coral])):
            ax.set_title(t)
            ax.barh(range(8),p[col],color=co,height=.57)
            ax.set(yticks=range(8),yticklabels=year,ylim=(7.55,-.6),xlabel='Power difference (MW)',xlim=(-260,59) if j<2 else (0,390),xticks=([-200,-100,0] if j<2 else [0,100,200,300]))
            ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
            ax.axvline(0,c='.24',lw=.7)
            ax.grid(axis='x',color='.90',lw=.55)
            for y,v in enumerate(p[col]):
                ax.annotate((f'{v:+.1f}' if j<2 else f'{v:.1f}').replace('-','−'),(v,y),xytext=(3 if v>0 else -3,0),textcoords='offset points',ha='left'if v>0 else 'right',va='center')
        save_panel(fig,10)

def weight_comparisons():
    # Rank the median of eight event scores under each set of weights.
    designs=get('design_stages').dropna(subset=['four_local'])
    key=['pid','floor','slot','arm']
    assert not designs.duplicated(key+['event']).any()
    common=designs[designs.groupby(key).event.transform('size')==8]
    weights=np.random.default_rng(134).dirichlet(np.ones(4),64)
    weights=np.vstack((np.full(4,.25),weights))
    rows=[]
    for domain,n in [('R',313),('B',68)]:
        s=common[common.domain==domain]
        scores=pd.DataFrame(s[list('NCOR')].to_numpy()@weights.T,index=pd.MultiIndex.from_frame(s[key]))
        medians=scores.groupby(level=key).median().round(10)
        assert len(medians)==n
        k=int(np.ceil(n/10))
        selected=medians.rank(method='min')<=k
        assert selected.sum().eq(k).all()
        rows.append(pd.DataFrame({'domain':domain,'rho':medians.rank().corr()[0].iloc[1:],
                                  'bottom':selected.loc[selected[0]].mean().iloc[1:]}))
    return pd.concat(rows,ignore_index=True)

@mpl.rc_context(panel_style)
def draw_s15():
    t=weight_comparisons()
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.44),dpi=415)
    fig.subplots_adjust(left=.082,right=.985,bottom=.20,top=.89,wspace=.18)
    for ax,dom,ttl,co in zip(axs,['R','B'],['(a) Residential designs','(b) Commercial designs'],[blue,coral]):
        q=t[t.domain==dom]
        # Use six equal intervals per panel, with clearance for the markers at 100%.
        xmin, xstep, ymin = (.936, .01, .70) if dom=='R' else (.90, .02, .40)
        assert len(q)==64 and q.rho.between(xmin,1).all() and q.bottom.between(ymin,1).all()
        ax.set_title(ttl)
        ax.scatter(q.rho,q.bottom,s=34,c=co,alpha=.78,lw=.4,edgecolors='white',clip_on=False,zorder=3)
        ax.set(xlabel='Rank correlation with equal weights',xlim=(xmin,1.002),
               ylim=(ymin,1+.038*(1-ymin)),xticks=np.arange(.94 if dom=='R' else .9,1.001,xstep),
               yticks=np.linspace(ymin,1,7))
        ax.tick_params(axis='x',pad=8);ax.yaxis.set_major_formatter(mt.PercentFormatter(1,decimals=0))
        ax.grid(axis='y',color='.9',lw=.6)
    axs[0].set_ylabel('Lowest-tenth overlap')
    save_panel(fig,15)


if sys.argv[1:]==['--published']:
    draw_s8()
    draw_s10()
    draw_s15()
    sys.exit(0)

def fig(labels,h=3.48):
 global f,ax
 f,ax=plt.subplots(1,len(labels),figsize=(11,h),layout='constrained',squeeze=False)
 ax=ax[0]
 for j,(a,t) in enumerate(zip(ax,labels)):
  a.set_title('('+chr(97+j)+') '+t,weight='bold',loc='left',pad=9,fontsize=14);a.grid(axis='y',color='#EBEBEB')
 return ax
def save(i):
 for e in ['png','pdf']:f.savefig('output/figures/beri/S'+str(i)+'.'+e,dpi=330,bbox_inches='tight')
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
draw_s8()


v=get('peaks').query("domain=='fixed'")
for a,k,unit in zip(fig(['Peak demand at rated capacity','Peak demand at 70% capacity']),['N','C'],['GW','GW']):
 pair(a,v[v.step==15][k]/1000,v[v.step==60][k]/1000,'15 min','Hourly');yrs(a);a.set_ylabel(unit)
save(9)

draw_s10()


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
draw_s15()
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
v=pd.read_csv('result/figure_source_data/mass.csv')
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
for ext in ['png','pdf']:f.savefig('output/figures/beri/S12.'+ext,dpi=350,bbox_inches='tight')

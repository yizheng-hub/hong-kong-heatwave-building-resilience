"""Draw Fig. 6 from complete 2022 design scores. The optional argument is the output folder."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'output/figures/beri'
out.mkdir(parents=True, exist_ok=True)
s = pd.read_csv(root / 'result/figure_source_data/design_stages.csv')
stage = s[s.event == 85].dropna(subset=['four_local']).copy()
stage['weight'] = stage.hh.where(stage.domain == 'R', stage.area)
labels = {
    'res_public_rental': ('Public rental', '#174A7E'),
    'res_subsidised_sale': ('Subsidised sale', '#2F75B5'),
    'res_private_highrise': ('Private high-rise', '#5B9BD5'),
    'res_village_house': ('Village house', '#A6CEE3'),
    'res_old_lowrise_tenement': ('Tenement', '#75B7D3'),
    'com_office': ('Office', '#A50F15'),
    'com_retail': ('Retail', '#DE2D26'),
    'com_restaurant': ('Restaurant', '#FB6A4A'),
    'com_accommodation': ('Accommodation', '#C51B7D'),
    'com_education': ('Education', '#88419D'),
    'com_human_health': ('Healthcare', '#E6550D'),
    'com_data_centre': ('Data centre', '#F16913'),
    'com_other': ('Other commercial', '#FDAE6B'),
    'com_mixed_use_component': ('Mixed commercial', '#4D4D4D'),
}
cols = list('NCOR')
titles = ['Rated','Reduced','Outage','Recovery']
groups = dict(list(stage.groupby('pid')))
means = {k: np.average(t[cols+['four_local']], weights=t.weight, axis=0) for k,t in groups.items()}
order = sorted(groups, key=lambda k: (k.startswith('com'), means[k][-1]))
assert set(order) == set(labels) and stage.four_local.min() >= .30
mpl.rcParams.update({'font.family':('Times New Roman' if any(f.name=='Times New Roman' for f in mpl.font_manager.fontManager.ttflist) else 'DejaVu Serif'),
                     'font.size':12, 'axes.titlesize':15,'axes.titleweight':'bold',
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                     'axes.axisbelow':True,'legend.frameon':False})
fig = plt.figure(figsize=(11,8.5))
a = fig.add_axes([.146,.365,.375,.538])
b = fig.add_axes([.55,.365,.438,.538])
c = fig.add_axes([.065,.048,.922,.192])
a.set_title('(a) Service profiles by building type',loc='left',pad=10,x=-.355)
b.set_title('(b) BERI across designs',loc='left',pad=10)
for j,pid in enumerate(order):
    t = groups[pid]
    m = means[pid]
    col = labels[pid][1]
    y = 13-j
    a.add_patch(Rectangle((-.7,y-.34),.09,.68,fc=col))
    for k,v in enumerate(m[:4]):
        a.fill_between([k-.42,k+.42],y-.34,y+.34,color=mpl.colormaps['RdYlGn'](np.clip((v-.6)/.4,0,1)),alpha=.38,lw=0)
        a.text(k,y,f'{v:.3f}',ha='center',va='center',fontsize=12,weight='bold' if k==np.argmin(m[:4]) else 'normal')
    z,bins = np.histogram(t.four_local,bins=np.linspace(0,1,41))
    b.stairs(y+.68*z[12:]/z.max()-.32,bins[12:],baseline=y-.32,fill=True,color=col,alpha=.72)
    b.plot(m[-1],y-.02,'D',ms=5,markeredgecolor='white',color='black')
    b.text(.209,y,f'{m[-1]:.3f}',ha='center',va='center',weight='bold',size=12)
for ax in [a,b]:
    ax.set_ylim(-.5,13.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for y in np.arange(.5,13,1):
        ax.axhline(y,color='#eee' if y!=8.5 else '#999',lw=.7)
a.set(xlim=(-.72,3.5),yticks=range(14),yticklabels=[labels[k][0] for k in order[::-1]],xticks=range(4),xticklabels=titles)
b.set(xlim=(1.015,.145),yticks=[],xticks=[1,.8,.6,.4,.3,.209],xticklabels=['1.0','0.8','0.6','0.4','0.3','Mean'])
b.axvline(.28,color='#ccc',lw=.7)
b.grid(axis='x',alpha=.2)
c.set_title('(c) Stage scores for residential designs with similar BERI',x=-.057,loc='left',pad=42)
p = stage[stage.four_local.round(3) == .798].set_index('pid')
q = stage[(stage.four_local.round(3)==.764)&(stage.pid=='res_old_lowrise_tenement')&(stage.floor=='bottom')].sort_values('C')
assert len(q)==2
pairs = [(p.loc['res_private_highrise'],p.loc['res_village_house']), (q.iloc[0],q.iloc[1])]
for i,(pair,names) in enumerate(zip(pairs,[('Private high-rise','Village house'),('Tenement A','Tenement B')])):
    x = np.arange(4)*1.12+4.8*i
    c.text(.50*i+.005,1.11,'BERI %.3f' % pair[0].four_local,weight='bold',transform=c.transAxes,va='center')
    for j,(row,name,color) in enumerate(zip(pair,names,['#5B9BD5','#FDAE6B'])):
        pos = .5*i+.112+j*.202
        c.add_patch(Rectangle((pos,1.08),.02,.06,fc=color,transform=c.transAxes,clip_on=False))
        c.text(pos+.027,1.11,name,transform=c.transAxes,va='center')
        bars = c.bar(x+(j-.5)*.405,row[cols].astype(float),width=.385,color=color)
        c.bar_label(bars,fmt='%.3f',padding=2,fontsize=11)
c.axvline(4.08,color='#bbb',lw=.7)
c.set(xlim=(-.72,8.88),ylim=(0,1.16),yticks=[0,.25,.5,.75,1],ylabel='Stage score',
      xticks=np.r_[np.arange(4)*1.12,np.arange(4)*1.12+4.8],xticklabels=titles*2)
c.grid(axis='y',color='#e8e8e8',lw=.65)
for ext in ['png','pdf']:
    fig.savefig(out / ('Fig6.'+ext),dpi=460,bbox_inches='tight',pad_inches=.045)

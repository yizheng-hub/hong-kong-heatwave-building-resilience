"""Draw Figs. 4 and 5 from the local spatial archive and event summaries."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
import geopandas as gp,shapely
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,LogNorm,ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import PolyCollection
r=Path(__file__).resolve().parents[1]
(r/'output/figures/beri').mkdir(parents=True, exist_ok=True)
d=Path(sys.argv[1]) if len(sys.argv)>1 else r/'result/figure_source_data'
if not (d/'stock85.parquet').is_file():
 raise FileNotFoundError("Pass the directory containing the local spatial archive for Figs. 4 and 5.")
s=pd.read_parquet(d/'stock85.parquet')
g=pd.read_parquet(d/'footprints.parquet').loc[s.index]
assert g.index.is_unique and np.allclose(s.GFA,g.GFA)
geo=gp.GeoSeries.from_wkb(g.wkb_lonlat,crs=4326).to_crs(2326)
reg=['Ho_Man_Tin','Mong_Kok','Tsim_Sha_Tsui']
u=pd.read_csv(d/'windows.csv').query('not high').set_index('domain')

mpl.rcParams.update({'font.family':'Times New Roman','font.size':12,'axes.titlesize':13,'axes.titleweight':'bold','pdf.fonttype':42,'legend.frameon':False})
names=['Public rental','Subsidised sale','Private high-rise','Tong lau','Village house','Office','Retail','Restaurant','Accommodation','Education','Healthcare','Data centre','Other commercial','Mixed use']
labels='res_public_rental res_subsidised_sale res_private_highrise res_old_lowrise_tenement res_village_house com_office com_retail com_restaurant com_accommodation com_education com_human_health com_data_centre com_other mixed'.split()
colors='#174A7E #2F75B5 #5B9BD5 #75B7D3 #A6CEE3 #A50F15 #DE2D26 #FB6A4A #C51B7D #88419D #E6550D #F16913 #FDAE6B #4D4D4D'.split()
legend=[Patch(color=c,label=n) for c,n in zip(colors,names)]
missing='#6D7075'
na='#B4B8BB'
s['type']=pd.read_parquet(d/'atlas207_pid.parquet').pid.map(dict(zip(labels,range(14))))
assert s.type.notna().all()
s['E']=s['0085_N_kWh']/s.GFA
s['P']=s['0085_pop_Kh']  # Room occupancy integrated over the outage, scaled to resident counts.
s['loss']=s.B70/s.H_C
assert (s.P.dropna()>0).all() and s.P.isna().equals(s.people.eq(0))
np.testing.assert_allclose(s.P.sum(),u.loc['HK','person_Kh'])
for a,y in s.groupby('region'):
 m=y.BERI.notna()
 np.testing.assert_allclose([y['0085_N_kWh'].sum()/y.GFA.sum(),y.P.sum(),y.GFA[m].sum()/y.GFA.sum(),np.average(y.BERI[m],weights=y.GFA[m])],u.loc[a,['kWh_m2','person_Kh','coverage','BERI']].values.astype(float))
def cm(x,lo=0,hi=1,bad=missing):return ListedColormap(mpl.colormaps[x](np.linspace(lo,hi,256))).with_extremes(bad=bad)
settings={'type':(ListedColormap(colors),Normalize(-.5,13.5),'','neither'),
'E':(cm('YlOrRd',.06),Normalize(0,15),'kWh/m²','max'),
'DH32':(cm('YlGn',.05),Normalize(0,14),'K h','neither'),
'P':(cm('PuRd',.1,bad=na),LogNorm(1,1e4),'person·K·h','both'),
'loss':(cm('BuPu',.09),Normalize(0,.9),'K','neither'),
'BERI':(cm('RdYlGn'),Normalize(.6,1),'','neither')}
def scale(a,k,length,fontsize=11):
 x0,x1,y0,y1=a.axis()
 x=x0+.03*(x1-x0);y=y0+.02*(y1-y0)
 a.plot([x,x+length],[y,y],lw=2,color='black',zorder=5)
 a.text(x+length/2,y+.024*(y1-y0),k,ha='center',fontsize=fontsize,zorder=4,bbox={'fc':'white','ec':'none','alpha':.8,'pad':0})
def save(f,i):
 path=r/'output/figures/beri'/('Fig'+str(i))
 for ext in ['.png','.pdf']:f.savefig(str(path)+ext,dpi=450,bbox_inches='tight',pad_inches=.06)
 plt.close(f)
def cb(f,a,m,k):
 _,_,unit,ex=settings[k]
 c=f.colorbar(m,cax=a.inset_axes([1.015,.06,.034,.87]),extend=ex)
 c.ax.tick_params(labelsize=11,length=2)
 if unit:c.set_label(unit,labelpad=3)
 if k=='BERI':c.set_ticks([.6,.7,.8,.9,1])
 if k=='loss':c.set_ticks([0,.3,.6,.9])
 if k=='DH32':c.set_ticks([0,3,6,9,12,14])
land=gp.read_parquet(d/'housing_market_areas.geoparquet').to_crs(2326)
pt=geo.centroid
f,ax=plt.subplots(3,2,figsize=(11,10.6),gridspec_kw={'wspace':.42,'hspace':.17})
f.subplots_adjust(left=.015,right=.89,top=.96,bottom=.06)
for a,k,t in zip(ax.flat,['type','E','DH32','P','loss','BERI'],['(a) Building type','(b) Rated electricity intensity','(c) Outage overheating above 32 °C','(d) Residential heat exposure','(e) Mean departure at 70% capacity','(f) Building Energy Resilience Index']):
 land.plot(ax=a,color='#D5DBD7',edgecolor='#AEB7B4',linewidth=.1,zorder=0)
 c,n,_,_=settings[k]
 m=a.scatter(pt.x,pt.y,c=s[k],cmap=c,norm=n,s=.64,lw=0,plotnonfinite=True)
 a.margins(.015);a.axis('off');a.set_title(t,loc='left')
 if k=='type':
    a.legend(handles=legend,loc='center left',bbox_to_anchor=(.99,.5),fontsize=10.4,handlelength=.8,handletextpad=.4,labelspacing=.16,borderpad=0)
    scale(a,'10 km',10000)
 else:cb(f,a,m,k)
f.legend(handles=[Patch(color=missing,label='Unavailable outage response or score'),Patch(color=na,label='No assigned residential population')],loc='lower center',ncol=2)
save(f,4)
roads=gp.read_parquet(d/'atlas207_roads.parquet')
y=pd.read_csv(d/'atlas207_Wm2.csv',index_col=0,parse_dates=True)
use_legend=[Patch(color=c,label='Older tenement' if label=='Tong lau' else label) for c,label in zip(colors,names)]
mpl.rcParams.update({'xtick.direction':'in','ytick.direction':'in','axes.titlelocation':'left'})
f=plt.figure(figsize=(11.9,14),dpi=450)
gs=f.add_gridspec(11,4,height_ratios=[3.1,.47,1.03,1.01,3.1,.47,1.03,1.01,3.1,.47,1.03],left=.063,right=.981,bottom=.226,top=.967,hspace=0,wspace=.103)
mps=[]
for j,district in enumerate(reg):
 mask=s.region.eq(district)
 g=geo[mask];data=s[mask]
 box=g.total_bounds
 lines=roads.clip(shapely.box(*box))
 pieces,idx=shapely.get_parts(g.to_numpy(),return_index=True)
 vs=[np.asarray(poly.exterior.coords) for poly in pieces]
 for i,(k,name) in enumerate(zip(['type','E','DH32','BERI'],[district.replace('_',' '),'Electricity intensity','Outage DH32','BERI'])):
    ax=f.add_subplot(gs[4*j,i])
    lines.plot(ax=ax,color='#CFD7DE',linewidth=.48)
    cm0,n,_,ex=settings[k]
    m=PolyCollection(vs,array=data[k].to_numpy()[idx],norm=n,cmap=cm0,edgecolor='#7E8788',linewidth=.045,rasterized=True)
    ax.add_collection(m);ax.autoscale();ax.margins(.02);ax.axis('off');ax.set_aspect('equal',adjustable='datalim')
    ax.set_title('('+chr(97+j*5+i)+') '+name,loc='left',pad=5)
    if i==0:scale(ax,'250 m',250,12)
    elif j==0:mps.append((m,ex))
 ax=f.add_subplot(gs[4*j+2,:])
 for scenario,color,ls in [('N','#357db1','-'),('C','#e98554','--')]:
    ax.plot(y.index,y[district+scenario],color=color,lw=1.5,ls=ls,label='Rated' if scenario=='N' else '70% capacity')
 ax.tick_params(axis='x',pad=8);ax.set_ylim(0,45);ax.set_yticks([0,20,40]);ax.set_xlim(y.index[0],y.index[-1]);ax.set_ylabel('W/m²')
 ax.spines[['right','top']].set_visible(False)
 ax.set_xticks(y.index[::192],y.index[::192].strftime('%d %b'));ax.grid(alpha=.25)
 ax.set_title('('+chr(101+j*5)+') '+district.replace('_',' ')+'   |   '+f'{u.loc[district,"kWh_m2"]:.2f} kWh/m² at rated capacity',loc='left',pad=4)

axs=list(f.axes)
# Align the two legend boxes below the last time axis, including its date labels.
f.canvas.draw()
rend=f.canvas.get_renderer()
bottom=min(axs[-1].get_tightbbox(rend).y0,axs[-1].bbox.y0)/f.bbox.height
ykey=bottom-7/72/14
def outline(x,y,w,h):
 f.add_artist(Rectangle((x,y),w,h,edgecolor='#82919c',lw=.8,ls=(0,(4,3)),facecolor='none',transform=f.transFigure))
def head(txt,x,y):
 f.text(x,y,txt,fontweight='bold',fontsize=12.7,va='top',ha='center')
f.legend(handles=axs[-1].lines[:2],title='Power (e, j, o)',title_fontproperties={'weight':'bold','size':12.7},loc='upper center',bbox_to_anchor=(.896,ykey),borderaxespad=0,borderpad=0,handlelength=2.3,handletextpad=.7,labelspacing=.8)
lg2=f.legend(handles=use_legend,title='Building use (a, f, k)',title_fontproperties={'weight':'bold','size':12.7},loc='upper center',bbox_to_anchor=(.413,ykey),ncol=5,borderaxespad=0,borderpad=0,handlelength=1,handletextpad=.37,columnspacing=1.47,labelspacing=.26)
f.canvas.draw()
ymin=lg2.get_window_extent(rend).y0/f.bbox.height-.005
outline(.024,ymin,.781,ykey+.004-ymin);outline(.817,ymin,.159,ykey+.004-ymin)
for i,(pmap,ex) in enumerate(mps):
 x=.024+i*.321
 xcenter=x+.155
 outline(x,ymin-.069,.310,.061)
 head(['Electricity intensity (b, g, l)    kWh/m²','Outage DH32 (c, h, m)    K·h','BERI (d, i, n)'][i],xcenter,ymin-.015)
 lab=f.add_axes([x+.023,ymin-.045,.264,.011])
 cb=f.colorbar(pmap,cax=lab,orientation='horizontal',extend=ex)
 cb.set_ticks([[0,5,10,15],[0,3,6,9,12,14],[.6,.7,.8,.9,1]][i])
 cb.ax.tick_params(length=2,pad=3)
tx=f.text(.512,ymin-.086,'Unavailable values in the DH32 and BERI maps',ha='center',va='center',fontsize=12)
k=tx.get_window_extent(rend).width/f.bbox.width
f.add_artist(Rectangle((.488-k/2,ymin-.0915),.016,.011,facecolor=missing,edgecolor='none',transform=f.transFigure))
for ext in ['pdf','png']:
 f.savefig(r/'output/figures/beri'/('Fig5.'+ext),dpi=f.dpi,bbox_inches='tight',pad_inches=.065)
plt.close(f)

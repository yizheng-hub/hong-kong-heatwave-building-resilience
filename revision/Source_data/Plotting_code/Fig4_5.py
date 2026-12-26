from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
Path('Rendered').mkdir(exist_ok=True)
from pathlib import Path
import hashlib,json,sys
import pandas as pd,numpy as np
import geopandas as gp,shapely
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.colors import Normalize,LogNorm,ListedColormap
from matplotlib.patches import Patch
from matplotlib.collections import PolyCollection
r=Path(__file__).resolve().parents[1]
d=r/'Figure_source_data'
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
def scale(a,k,length):
 x0,x1,y0,y1=a.axis()
 x=x0+.03*(x1-x0);y=y0+.02*(y1-y0)
 a.plot([x,x+length],[y,y],lw=2,color='black',zorder=5)
 a.text(x+length/2,y+.024*(y1-y0),k,ha='center',fontsize=11,zorder=4,bbox={'fc':'white','ec':'none','alpha':.8,'pad':0})
def save(f,i):
 path=r/'Rendered'/('Fig'+str(i))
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
f=plt.figure(figsize=(12.8,13.4))
gs=f.add_gridspec(6,4,height_ratios=[3,1]*3,left=.052,right=.93,bottom=.093,top=.965,hspace=.53,wspace=.41)
for j,district in enumerate(reg):
 mask=s.region.eq(district)
 g=geo[mask];data=s[mask]
 box=g.total_bounds
 lines=roads.clip(shapely.box(*box))
 pieces,idx=shapely.get_parts(g.to_numpy(),return_index=True)
 vs=[np.asarray(poly.exterior.coords) for poly in pieces]
 for i,(k,name) in enumerate(zip(['type','E','DH32','BERI'],[district.replace('_',' '),'Electricity intensity','Outage DH32','BERI'])):
    a=f.add_subplot(gs[2*j,i])
    lines.plot(ax=a,color='#CFD7DE',linewidth=.42)
    c,n,_,_=settings[k]
    m=PolyCollection(vs,array=data[k].to_numpy()[idx],norm=n,cmap=c,edgecolor='#7E8788',linewidth=.045)
    a.add_collection(m);a.autoscale();a.margins(.02);a.axis('off');a.set_aspect('equal')
    a.set_title('('+chr(97+j*5+i)+') '+name,loc='left',pad=5)
    if i:cb(f,a,m,k)
    else:scale(a,'250 m',250)
 a=f.add_subplot(gs[2*j+1,:])
 for b,color,ls in [('N','#174A7E','-'),('C','#DF700B','--')]:
    a.plot(y.index,y[district+b],color=color,lw=1.35,ls=ls,label='Rated' if b=='N' else '70% capacity')
 a.set_ylim(0,45);a.set_yticks([0,20,40]);a.set_xlim(y.index[0],y.index[-1]);a.set_ylabel('W/m²')
 a.spines[['right','top']].set_visible(False)
 a.set_xticks(y.index[::192],y.index[::192].strftime('%d %b'));a.grid(alpha=.25)
 a.set_title('('+chr(101+j*5)+') '+district.replace('_',' ')+'   |   '+f'{u.loc[district,"kWh_m2"]:.2f} kWh/m² at rated capacity',loc='left',pad=3)
 a.legend(ncol=2,loc='lower right',bbox_to_anchor=(1,.87))
f.legend(handles=legend+[Patch(color=missing,label='Unavailable')],loc='lower center',ncol=5,handlelength=1,handletextpad=.45,columnspacing=1.8,labelspacing=.3)
save(f,5)

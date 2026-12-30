from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
Path('output/figures/beri').mkdir(parents=True, exist_ok=True)
from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import shapely,shutil
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch
from matplotlib.collections import PolyCollection
r=Path(__file__).resolve().parents[1]
d=r/'result/figure_source_data'
def get(src):
 p=d/Path(src).name
 return pd.read_csv(p,dtype={'event':str})
mpl.rcParams.update({'font.family':'Times New Roman','font.size':12,'axes.titlesize':13,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.axisbelow':True,'legend.frameon':False})
blue,red,sky,orange,grey='#174A7E','#A50F15','#5B9BD5','#E6550D','#818993'
def save(f,n):
 p=r/'output/figures/beri'/n
 f.savefig(str(p)+'.pdf',bbox_inches='tight',pad_inches=.06)
 f.savefig(str(p)+'.png',bbox_inches='tight',pad_inches=.06,dpi=450)
 plt.close(f)
def lab(a,t):a.set_title(t,loc='left',pad=9)
fig,ax=plt.subplots(1,2,figsize=(10,3.65),layout="constrained")
a=ax[0];lab(a,"(a) Daily cooling electricity (kWh)")
z=get("rental.csv").query("arm=='all' and season!='year'").set_index("group")
for i,key in enumerate(["summer","winter"]):
 t=z[z.season==key]
 a.plot([i,i],t.loc["conditional",["lo_cool","hi_cool"]],lw=4,color="#AAAAAA",label="Range for 24 designs" if i==0 else None)
 a.scatter(i,t.loc["local","lo_cool"],c=blue,s=65,label="11 eligible designs" if i==0 else None,zorder=4)
 a.scatter(i-.075,[9.87*.41,5.04*.05][i],c=red,s=56,marker="D",label="80 monitored households" if i==0 else None)
a.set(xticks=[0,1],xticklabels=["May–Oct","Nov–Apr"],xlim=(-.3,1.5),ylim=(-.25,16));a.legend(fontsize=10,loc="upper right")
q=get("shape.csv");a=ax[1];lab(a,"(b) Hourly CVRMSE (%)")
for j,(model,name,col) in enumerate([("scaled","Scaled model",blue),("same_weekhour","Weekly baseline",red)]):
 a.bar(np.arange(4)+(j-.5)*.36,q[(q.model==model)&(q.period=="all")].set_index("group").loc[["T34","T814","PS","T57"]].CV,.36,color=col,label=name)
a.set_xticks(range(4),["T3–4","T8–14","P–S","T5–7"]);a.legend(loc="upper left")
save(fig,"S2")

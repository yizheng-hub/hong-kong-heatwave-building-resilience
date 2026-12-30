"""Draw stage ranks and the weakest stage of each persistently low-rated tenement."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'output/figures/beri'
out.mkdir(parents=True, exist_ok=True)
s = pd.read_csv(root / 'result/figure_source_data/design_stages.csv').dropna(subset=['four_local'])
key = ['pid', 'floor', 'slot', 'arm']
years = {49: 2005, 52: 2009, 54: 2012, 58: 2014, 66: 2017, 68: 2018, 85: 2022, 90: 2023}
assert set(s.event) == set(years) and not s.duplicated(key + ['event']).any()
mpl.rcParams.update({'xtick.direction':'in','ytick.direction':'in','font.family':'Times New Roman', 'font.size':13, 'pdf.fonttype':42,
                     'axes.spines.top':False, 'axes.spines.right':False, 'legend.frameon':False,
                     'axes.titlesize':14, 'axes.titleweight':'bold', 'axes.titlelocation':'left'})
outage, restored = '#8368A8', '#4B98A7'
fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.85),dpi=460, height_ratios=[1, 1.13])
fig.subplots_adjust(left=.085, right=.992, bottom=.084, top=.953, wspace=.255, hspace=.39)
c, d = axes[1]
for j, (domain, name, colour) in enumerate([('R','Residential','#4B98A7'), ('B','Commercial','#8968A4')]):
    a = axes[0,j]
    part = s[s.domain == domain]
    ranks = part[part.event == 85][list('COR')].round(10).rank(pct=True)
    assert len(ranks) == (480, 159)[j]
    k=int(np.ceil(len(ranks)/10))
    # Place the box edge between the last selected and the first unselected rank.
    cut=(k+0.5)/len(ranks)
    assert all((ranks<=cut).sum()==k)
    for stage, marker, col, label in [('O','o',outage,'Outage'), ('R','^',restored,'Restoration')]:
        both=((ranks.C<=cut)&(ranks[stage]<=cut)).sum()
        a.scatter(ranks.C, ranks[stage], s=16, alpha=.68, marker=marker, color=col, lw=0, label=f"{label} ({both}/{k})")
    a.plot([0,1],[0,1],color='gray',ls=':',lw=1,zorder=0)
    a.add_patch(Rectangle((0,0),cut,cut,fill=False,color='0.2',lw=.85,zorder=.8))
    a.set_title(f"({'ab'[j]}) {name} designs in 2022")
    a.set(xlabel='Reduced-capacity rank fraction', ylabel='Rank fraction', xlim=(-.02,1.03),
          ylim=(-.03,1.22), yticks=np.arange(0,1.01,.25))
    a.legend(ncol=2,fontsize=12,handlelength=1,handletextpad=.35,columnspacing=1.35,loc='upper center',markerscale=1.7)

    wide = part.pivot(index=key, columns='event', values='four_local').dropna()
    assert wide.shape == ((313, 68)[j],8)
    common = part.set_index(key).loc[wide.index].copy()
    for stage, marker in [('O','o-'), ('R','^--')]:
        rho = [g[['C', stage]].round(10).rank().corr().iloc[0,1]
               for _, g in common.groupby('event', sort=True)]
        c.plot(range(8),rho,marker,color=colour,label=f'{name} C–{stage}',ms=5)
    if domain == 'R':
        low = wide.round(10).rank(method='max') <= int(np.ceil(len(wide)/10))
        assert low.sum().eq(32).all()
        selected = common.loc[wide.index[low.all(axis=1)]].reset_index()
        scores = selected[list('NCOR')]
        assert scores.eq(scores.min(axis=1), axis=0).sum(axis=1).eq(1).all()
        selected['weakest'] = scores.idxmin(axis=1)
        matrix = selected.pivot(index=key, columns='event', values='weakest').sort_index()
        assert matrix.index.get_level_values('pid').unique().tolist() == ['res_old_lowrise_tenement']
        assert matrix.index.get_level_values('floor').tolist() == ['middle']*5 + ['top']*9
        assert matrix.eq('C').sum().tolist() == [10,13,12,11,14,10,7,1]
        assert (matrix.eq('C').any(axis=1) & matrix.eq('O').any(axis=1)).all()

c.set_title('(c) Stage rankings across heatwaves')
c.set(xticks=range(8), xticklabels=list(years.values()), ylim=(.35,1.18),
      yticks=[.4,.6,.8,1], xlabel='Heatwave year', ylabel='Spearman correlation')
c.legend(fontsize=10.5,ncol=2,loc='upper center',columnspacing=.85,handlelength=2)
c.tick_params(axis='x', labelsize=11.5)
c.grid(axis='y',lw=.5,color='.89')
d.set_title('(d) Weakest stage in 14 tenement designs')
d.imshow(matrix.eq('O').to_numpy(), aspect='auto', interpolation='nearest',
         cmap=ListedColormap(['#acd3ee','#ffbc98']))
for i, j in np.ndindex(matrix.shape):
    d.text(j,i,matrix.iat[i,j],ha='center',va='center',fontsize=10.2,color='#191919')
d.set(xticks=range(8),xticklabels=list(years.values()),yticks=[2,9],
      yticklabels=['Middle','Top'],xlabel='Heatwave year')
d.set_xticks(np.arange(.5,7),minor=True)
d.set_yticks(np.arange(.5,13),minor=True)
d.grid(which='minor', color='white',linewidth=.9)
d.axhline(4.5,color='white',lw=3)
d.tick_params(which='both',length=0,labelsize=11.5)
d.spines[['left','bottom']].set_visible(False)
for ext in ['png','pdf']:
    fig.savefig(out / f'Fig7.{ext}',dpi=fig.dpi,bbox_inches='tight',pad_inches=.07)

"""Reproduce building profiles, Table S5c and Table S5d from the release data."""
from pathlib import Path
from math import comb
import argparse
import numpy as np
import pandas as pd

data = Path(__file__).resolve().parent / "Source_data/Figure_source_data"
stages = list("NCOR")


def fraction(df, col, share):
    """Split the last tied score in proportion to the remaining area budget."""
    scores = df[col].round(10)
    totals = df.GFA.groupby(scores).sum()
    budget = share * totals.sum()
    cum = totals.cumsum()
    cut = cum.index[cum.searchsorted(budget)]
    selected = (scores < cut).astype(float) + (scores == cut) * (1 + (budget-cum[cut])/totals[cut])
    assert np.isclose(selected @ df.GFA, budget)
    return selected


def aggregate(folder):
    """Group by profile and neighbourhood, omitting coordinates and individual identifiers."""
    stock = pd.read_parquet(folder / 'stock85.parquet')
    stock['pid'] = pd.read_parquet(folder / 'atlas207_pid.parquet').pid
    df = stock.dropna(subset=['BERI']).copy()
    assert len(stock) == 217308 and len(df) == 215611
    df['region'] = df.region.fillna('Other')
    df['count'] = 1
    assert df.loc[df['0085_pop_Kh'].isna(), 'people'].eq(0).all()
    by = ['region','pid',*stages,'BERI']
    totals = ['count','GFA','0085_N_kWh','people','0085_pop_Kh']
    df[by[2:]] = df[by[2:]].round(10)
    groups = df.groupby(by, as_index=False)[totals].sum()
    return df, groups


def geography(folder, df):
    import shapely as sh
    from pyproj import Transformer
    footprints = pd.read_parquet(folder/'footprints.parquet').loc[df.index]
    np.testing.assert_allclose(footprints.GFA, df.GFA)
    xy = sh.get_coordinates(sh.point_on_surface(sh.from_wkb(footprints.wkb_lonlat.values)))
    x, y = Transformer.from_crs(4326, 2326, always_xy=True).transform(*xy.T)
    h = pd.read_parquet(folder/'housing_market_areas.geoparquet')
    i, j = sh.STRtree(sh.from_wkb(h.geometry.values)).query(sh.points(x,y),predicate='within')
    assert len(set(i)) == len(i)
    market = pd.Series(h.hma_eng.values[j], index=df.index[i])
    low = fraction(df,'BERI',.1) * df.GFA
    rates = low.groupby(market).sum()/df.GFA.groupby(market).sum()
    print('Market areas, coverage, local shares:',len(rates), df.GFA.iloc[i].sum()/df.GFA.sum(),
          rates[rates.index.str.contains('Lam Tsuen|Shap Pat Heung', case=False)])
    for step in (500,1000,2000):
        cells = (x//step).astype(int)*10000 + (y//step).astype(int)
        rate = low.groupby(cells).sum()/df.GFA.groupby(cells).sum()
        v = (rate-rate.mean()).to_numpy()
        k = rate.index.to_numpy()
        right = rate.index.get_indexer(np.r_[k+1,k+10000])
        ok = right >= 0
        left, right = np.tile(np.arange(len(v)),2)[ok], right[ok]
        def moran(u):
            return (u[left]*u[right]).mean()/(u*u).mean()
        rng = np.random.default_rng(42)
        print('Grid (m), Moran I, largest of 999 permutations:',step,moran(v),
              max(moran(rng.permutation(v)) for _ in range(999)))


def city(df):
    s = pd.read_csv(data/'scores.csv.gz',float_precision='round_trip')
    assert len(s) == df['count'].sum() == 215611
    assert s[stages].eq(s[stages].min(axis=1),axis=0).sum(axis=1).eq(1).all()
    weak = s[stages].idxmin(axis=1).value_counts()
    assert weak.to_dict() == dict(O=171325,C=41882,R=2404)
    print('Component quartiles:', s.BERI.quantile([.25,.5,.75]).to_list(), 'weakest:',weak.to_dict())
    print('Area (m2), area-weighted N C O R BERI:',df.GFA.sum(),np.average(df[stages+['BERI']],weights=df.GFA,axis=0))
    print('Exposure, per resident:',df['0085_pop_Kh'].sum(),df['0085_pop_Kh'].sum()/df.people.sum())
    housing = df[df.pid.str.startswith('res_')]
    selected = fraction(housing, 'BERI', .1)
    shares = [100 * (selected @ housing[col]) / housing[col].sum() for col in ('people', '0085_pop_Kh')]
    np.testing.assert_allclose(np.round(shares, 2), [10.22, 16.31])
    print('Lowest tenth by residential area, shares of residents and exposure (%):', np.round(shares, 2))
    for name, g in df[df.region!='Other'].groupby('region'):
        res = g[g.pid.str.startswith('res_')]
        print(name,'all BERI, housing BERI and O:',np.average(g.BERI,weights=g.GFA),
              np.average(res[['BERI','O']],weights=res.GFA,axis=0))
    print('S5c: area, electricity, residents, exposure, K h per resident, outage weakest, overlap')
    for share in [.05,.1,.2]:
        z = fraction(df,'BERI',share)
        o = fraction(df,'O',share)
        w = z*df.GFA
        h = df['0085_pop_Kh']
        vals = [100*share,100*(z@df['0085_N_kWh'])/df['0085_N_kWh'].sum(),100*(z@df.people)/df.people.sum(),
                100*(z@h)/h.sum(),(z@h)/(z@df.people),100*w[df[stages].idxmin(axis=1)=='O'].sum()/w.sum(),
                100*(np.minimum(o,z)@df.GFA)/w.sum()]
        print(np.round(vals,2))
        if share==.1:
            np.testing.assert_allclose(np.round(vals,2),[10,4.11,14.18,20.78,12.61,99.52,73.35])
            print('Selected stages:',np.average(df[stages],weights=w,axis=0))
            print('Area shares:',(w.groupby(df.pid).sum()/w.sum()).nlargest(4))
            print('Below and at boundary, fraction:',df.loc[z==1,'count'].sum(),
                  df.loc[z.between(0,1,inclusive='neither'),'count'].sum(),z[(z>0)&(z<1)].iloc[0])


def profiles():
    s = pd.read_csv(data/'design_stages.csv').fillna({'arm':'-'})
    s = s.dropna(subset=['four_local']).copy()
    s['wt'] = s.hh.where(s.domain=='R',s.area)
    u = s[s.event==85].copy()
    r = u[u.domain=='R'].copy()
    r['weak'] = r[stages].idxmin(axis=1)
    r['rounded'] = r.four_local.round(3)
    n = sum(comb(i,2) for i in r.rounded.value_counts())
    diff = n - sum(comb(i,2) for i in r.groupby(['rounded','weak']).size())
    assert (len(r),n,diff) == (480,291,154)
    print('Pairs with equal rounded scores and different weakest stages:',n,diff)
    ten = 'res_old_lowrise_tenement'
    means = {k:np.average(g[stages+['four_local']],axis=0,weights=g.wt) for k,g in u.groupby('pid')}
    gap = means['res_public_rental']-means[ten]
    print('BERI gap, C and O contribution, share:',gap[-1],gap[1:3].sum()/4,gap[1:3].sum()/(4*gap[-1]))
    def floors(pid):
        rows = u[u.pid==pid]
        return pd.DataFrame({k:[g.wt.sum()/rows.wt.sum(),*np.average(g[['four_local','DH32','O']],axis=0,weights=g.wt)]
                             for k,g in rows.groupby('floor')},index=['weight','BERI','DH32','O']).T
    office, edu = floors('com_office'), floors('com_education')
    print('S5d:',floors(ten),office,edu,'Retail',floors('com_retail'),sep='\n')
    equal_mix = office.weight @ edu.O
    print('Reweighted education O, fraction of gap closed:',equal_mix,
          (equal_mix-means['com_education'][2])/(means['com_office'][2]-means['com_education'][2]))
    common = s[s.groupby(['pid','floor','slot','arm']).event.transform('size')==8]
    assert np.isclose(gap[1:3].sum()/(4*gap[-1]),.7126,atol=.0001)
    g = common[common.pid==ten]
    print('Common tenements by floor:',g.groupby('floor').size()/8)
    assert (g.groupby('floor').size()/8).to_dict()==dict(bottom=19,middle=23,top=24,single=20)
    for event,t in g.groupby('event'):
        m = {k:np.average(v.four_local,weights=v.wt) for k,v in t.groupby('floor')}
        assert m['top'] < min(m['bottom'],m['middle'])
    b = common[common.domain=='R'].pivot(index=['pid','floor','slot','arm'],columns='event',values='four_local')
    low = b[b.round(10).rank(method='max').le(32).all(axis=1)]
    assert low.index.get_level_values('floor').value_counts().to_dict()=={'top':9,'middle':5}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',type=Path,help='Rebuild grouped inputs and check spatial clustering from local mapping files')
    args = parser.parse_args()
    released = pd.read_csv(data/'area_profiles.csv',float_precision='round_trip')
    if args.local:
        stock, rebuilt = aggregate(args.local)
        pd.testing.assert_frame_equal(released,rebuilt)
        geography(args.local,stock)
    profiles()
    city(released)

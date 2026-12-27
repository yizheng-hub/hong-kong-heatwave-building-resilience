"""Reproduce the paired comparisons in Sections 3.5–3.7 from simulation summaries."""
from pathlib import Path
import numpy as np
import pandas as pd

data = Path(__file__).resolve().parent / 'Source_data/Figure_source_data'
key = ['pid', 'floor', 'slot', 'arm']
events = {49:2005, 52:2009, 54:2012, 58:2014, 66:2017, 68:2018, 85:2022, 90:2023}


def recurrence(s):
    for unit, n in [('R',313), ('B',68)]:
        part = s[s.domain == unit]
        x = part.pivot(index=key, columns='event', values='four_local').dropna()
        assert x.shape == (n, 8)
        shared = part.set_index(key).loc[x.index]
        for _, g in shared.groupby('event'):
            rho = g[list('COR')].round(10).rank().corr()
            assert rho.loc['C', 'R'] > rho.loc['C', 'O']
        diffs = {events[i]:(x[i] - x.drop(columns=i).median(axis=1)).abs().mean() for i in x}
        print(unit, 'Table S8b, absolute differences by event', pd.Series(diffs).round(4).to_dict(),
              'mean', np.mean(list(diffs.values())))
        if unit == 'B':
            weak = shared.pivot(columns='event',values='O').le(.5).sum(axis=1) >= 2
            low = x.median(axis=1).round(10).rank(method='max') <= 7
            assert weak.sum() == 16 and (weak & low).sum() == 6
            continue
        low = x.round(10).rank(method='max') <= 32
        assert low.sum().eq(32).all()
        stable = shared.loc[x.index[low.all(axis=1)]].copy()
        assert len(stable) == 112 and (stable.index.get_level_values('pid') == 'res_old_lowrise_tenement').all()
        stable['excess'] = stable.DH32 / stable.Hocc
        stable['weakest'] = stable[list('NCOR')].idxmin(axis=1)
        stage = stable.pivot(columns='event', values='weakest')
        assert stage.eq('C').sum().tolist() == [10,13,12,11,14,10,7,1]
        assert stage.nunique(axis=1).eq(2).all()
        profile = stable.groupby('event')[['C','O','excess']].median()
        profile['C lowest'] = stage.eq('C').sum()
        profile['O lowest'] = stage.eq('O').sum()
        print('Table S8b and occupied temperature excess', profile.rename(index=events).round(3))
        delta = stable[stable.event == 90][['O','C']] - stable[stable.event == 66][['O','C']]
        assert delta.O.lt(0).sum() == 14 and delta.C.gt(0).sum() == 12
        np.testing.assert_allclose(profile.loc[[66,90], 'excess'],[.611,2.098],atol=.0005)
        print('2017 to 2023: O lower in', delta.O.lt(0).sum(), 'and C higher in', delta.C.gt(0).sum())



def outage_weather():
    """Table S1 starts, using 24 hourly dry-bulb simulation inputs in local time."""
    hourly = pd.read_csv(data/'outage_temperatures.csv', parse_dates=['timestamp_hkt'])
    t = hourly.set_index('timestamp_hkt').outdoor_C.sort_index()
    assert t.index.is_unique and len(t) == 48
    for start, onset, mean in [('2017-08-22 13:00', 36.9, 29.39), ('2023-07-26 15:00', 35.4, 31.86)]:
        hours = pd.date_range(start, periods=24, freq='h', tz='Asia/Hong_Kong')
        window = t.loc[hours]
        assert window.notna().all()
        np.testing.assert_allclose([window.iloc[0], window.mean()], [onset, mean], atol=.005, rtol=0)
        print(f'{hours[0]}: onset {window.iloc[0]:.1f} C, 24 h mean {window.mean():.2f} C')


def cooling(s):
    hours = pd.read_csv(data/'cooling_load_hours.csv')
    d = s.dropna(subset=['dB','H']).merge(hours,on=key+['event'],validate='1:1')
    assert len(d) == len(hours) == s.dB.count()
    assert d.hours_at_limit.between(0,d.H+1e-10).all() and d.H.gt(0).all()
    d = d[d.groupby(key).event.transform('nunique') == 8].copy()
    assert d.groupby('domain').size().to_dict() == {'B':170*8, 'R':323*8}
    d['share_pct'] = 100*d.hours_at_limit/d.H
    d['extra_K'] = d.dB/d.H
    cols = ['share_pct','extra_K']
    types = d[d.event == 85].groupby('pid')[cols].mean()
    print('2022 means by design type',types)
    print('Range of event means',d.groupby(['domain','event'])[cols].mean().groupby(level=0).agg(['min','max']))
    pairs = types.loc[['res_old_lowrise_tenement','res_private_highrise']]
    np.testing.assert_allclose(pairs.share_pct,[31.1,12.5],atol=.05)
    np.testing.assert_allclose(pairs.extra_K,[.636,.239],atol=.0005)


def demand():
    d = pd.read_csv(data/'event_demand.csv', parse_dates=['peak_time'])
    assert set(d.event) == set(events) and len(d) == 8
    d.index = d.event.map(events)
    assert d.peak_time.dt.year.eq(d.index).all()
    assert d.limited_total_MWh.lt(d.total_MWh).all()
    assert d.index[d.limited_peak_MW > d.peak_MW].tolist() == [2009, 2017]
    sunday = (d.peak_time.dt.weekday == 6) & (d.peak_time.dt.strftime('%H:%M') == '13:45')
    assert sunday.sum() == 4 and sunday.equals(d.education_change_pct.notna())
    print('Sunday change in education demand (%)', d.education_change_pct.mean())
    for col, years, change in [('peak_MW', [2022, 2009], 1.10),
                               ('hourly_peak_MW', [2022, 2009], .93),
                               ('total_MWh', [2018, 2022], 11.48)]:
        pair = d[col].nlargest(2)
        assert pair.index.tolist() == years
        a, b = pair
        tie = 100 * (a - b) / (a + b)
        np.testing.assert_allclose(tie, change, atol=.005)
        print(col, pair.to_dict(), 'equal and opposite changes to tie (%)', tie)
    pair = d.excluding_education_MW.nlargest(2)
    assert pair.index.tolist() == [2023, 2022]
    np.testing.assert_allclose(pair, [6864, 6824], atol=.5, rtol=0)
    print('Highest two peaks excluding education (MW)', pair.to_dict())


def storage():
    d = pd.read_csv(data/'storage_pairs.csv')
    counts = d.groupby(['pid','year']).size().unstack()
    assert counts.shape == (5,3) and counts.eq(1).all().all()
    np.testing.assert_allclose(d.groupby('year').delta_Kh.median(),[-.209,-.465,-.689],atol=.0005)
    print('Median change in degree-hours', d.delta_Kh.median(), d.groupby('year').delta_Kh.median())
    print('Change in hours above 32 C',d.delta_h.value_counts())
    extra = d.delta_S - d.delta_S0
    assert (d.delta_Kh < 0).sum() == 14 and (d.delta_S < 0).sum() == 14
    assert d.delta_h.value_counts().to_dict() == {0:10, -.25:2, -.5:3}
    assert (extra > 0).sum() == 4 and ((extra > 0) & (d.delta_S < 0)).sum() == 3
    print('Greater additional deficit after restoration',d[extra > 0])


if __name__ == '__main__':
    s = pd.read_csv(data/'design_stages.csv')
    assert set(s.event) == set(events)
    recurrence(s)
    outage_weather()
    cooling(s)
    demand()
    storage()

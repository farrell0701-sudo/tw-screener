# 可行性盤點（不看任何報酬）：事件型放空——各事件每年幾次、當天有股票期貨（近 20 日量中位 ≥10 口）的有幾次、其中一口 ≤15 萬的有幾次；2015～2024-11、全部代碼
import textwrap; from pathlib import Path
E = Path(__file__).resolve().parents[2] / 'exp' / 'M501.py'; t_ = E.read_text(encoding='utf-8'); __file__ = str(E); exec('import os, io, contextlib')
with contextlib.redirect_stdout(io.StringIO()): exec(textwrap.dedent(t_[t_.index("    nd = Path"):t_.index("    # 程式核對")])); D = build(np.ones(len(par), bool))
S = '/home/claude/tw-data-v1.1.1/staged/'; price = np.asarray(G['wb'].f('price_raw').a, float); days = pd.DatetimeIndex(dt); ix = {s: i for i, s in enumerate(np.asarray(sid).astype(str))}; Y0, Y1 = pd.Timestamp('2015-01-01'), pd.Timestamp('2024-11-24')
def rep(n, ev):   # ev：[(日期, 代碼)]
    o = []
    for d_, s in ev:
        d_ = pd.Timestamp(d_)
        if not (Y0 <= d_ <= Y1) or str(s) not in ix: continue
        i = int(days.searchsorted(d_)); k = FV.index.searchsorted(d_, side='right') - 1; v = FV.iloc[k].get(str(s), np.nan) if i < len(days) else np.nan; p = price[min(i, len(days) - 1), ix[str(s)]]; o.append((d_.year, v >= 10, v >= 10 and p * 2000 <= 150000, d_))
    o = pd.DataFrame(o, columns=['y', 'f', 's', 'd']); yr = (Y1 - Y0).days / 365.25; mx = o[o.f].groupby(o.d.dt.to_period('M')).size(); print(f'{n}：每年 {len(o) / yr:.0f} 次；空得到 {o.f.sum() / yr:.0f} 次；一口 ≤15 萬 {o.s.sum() / yr:.0f} 次｜空得到的月份分布 中位 {mx.reindex(pd.period_range("2015-01", "2024-11", freq="M")).fillna(0).median():.0f}／月、完全沒有的月份 {(mx.reindex(pd.period_range("2015-01", "2024-11", freq="M")).fillna(0) == 0).mean():.0%}')
g = D[D.G3]; prev = {}; new, old = [], []; last = None
for t in sorted(D.t.unique()):
    cur = set(g.j[g.t == t]); (new.extend((days[t], sid[j]) for j in cur - last), old.extend((days[t], sid[j]) for j in cur & last)) if last is not None else None; last = cur
rep('①營收驚喜轉差、剛進「反 SP」名單', new); rep('  （對照：上個月就在名單裡）', old)
x = pd.read_parquet(S + 'TaiwanStockDispositionSecuritiesPeriod/' + __import__('os').listdir(S + 'TaiwanStockDispositionSecuritiesPeriod')[0]); rep('②被處置（第一次）', x[x.disposition_cnt.astype(str).str.contains('1|一')][['date', 'stock_id']].drop_duplicates().itertuples(index=False)) ; print('   處置次數欄位', x.disposition_cnt.astype(str).value_counts().head(4).to_dict())
import glob
x = pd.concat([pd.read_parquet(p) for p in glob.glob(S + 'TaiwanStockConvertibleBondInfo/*.parquet')]); x['s'] = x.cb_id.astype(str).str[:4]; x['d'] = pd.to_datetime(x.InitialDateOfConversion, errors='coerce') - pd.DateOffset(months=3); rep('③發行可轉債（掛牌日用開始轉換日往前 3 個月推估）', x.dropna(subset=['d'])[['d', 's']].itertuples(index=False))
x = pd.concat([pd.read_parquet(p) for p in glob.glob(S + 'TaiwanStockMarginShortSaleSuspension/*.parquet')]); rep('④現金增資（停券原因，停券起日）', x[x.reason.astype(str).str.contains('現金增資|現增')][['date', 'stock_id']].drop_duplicates().itertuples(index=False)); rep('⑤減資（停券起日）', x[x.reason.astype(str).str.contains('減資')][['date', 'stock_id']].drop_duplicates().itertuples(index=False))

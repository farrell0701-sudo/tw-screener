"""台指期多週期看圖工具——把 K 棒資料包進單一 HTML 檔（雙擊即可開，不需網路）。

用法：python lab/workbench/kview/build.py
輸出：lab/cache/kview/台指期看圖.html（lab/cache 不入庫；**輸出檔含價格資料，只能留在本機，不可放進公開 repo 或公開連結**）

資料範圍（只放探索段，看圖等於看過資料）：
  day  日盤 1 分 K 2011-01～2016-12；另附 2007～2010 日 K 當背景
  all  全日盤 1 分 K 2017-05-15～2020-12-31（夜盤歸屬下一個交易日，與 lab/workbench/notes/txf_snr_fresh.py 的 load 相同）
  2021 年起一律不讀。
連續合約：到期日在當天之後的最近月（結算日當天已換到次月）；同時附換月還原係數（同日同時點兩合約收盤比）。
"""
import base64, gzip, io, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; LAB = HERE.parents[1]; OUT = LAB / 'cache/kview'; OUT.mkdir(parents=True, exist_ok=True)
ROOT = LAB.parents[1]; MIN = Path(os.environ.get('TWD_MIN', ROOT / 'tw-data')) / 'staged/TaiwanFuturesTX1min'; DAY = Path(os.environ.get('TWDATA', ROOT / 'tw-data-v1.1.1')) / 'staged'
LAST = pd.Timestamp('2020-12-31')          # 不可改晚：2021 年起是確認段與保留集
SETS = [dict(id='day', name='日盤 2011～2016', y=(2011, 2016), a='2011-01-01', b='2016-12-31', ses=['day'], pre=(2007, 2010)),
        dict(id='all', name='全日盤 2017/5～2020', y=(2017, 2020), a='2017-05-15', b='2020-12-31', ses=['day', 'night'], pre=None)]
s = pd.read_parquet(DAY / 'TaiwanFuturesFinalSettlementPrice/all.parquet'); s = s[(s.futures_id == 'TX') & s.contract_month.astype(str).str.fullmatch(r'\d{6}')]
EX = {str(m): pd.Timestamp(str(d)[:10]) for m, d in zip(s.contract_month, s.date)}; MSET = set(EX.values())
o = pd.read_parquet(DAY / 'TaiwanOptionFinalSettlementPrice/all.parquet'); idc = next(c for c in o.columns if c.endswith('_id')); mc = next(c for c in o.columns if c.startswith('contract'))
o = o[(o[idc] == 'TXO') & o[mc].astype(str).str.contains('W')]; WSET = {pd.Timestamp(str(d)[:10]) for d in o.date} - MSET

def planes(a, dt):
    b = np.ascontiguousarray(a.astype(dt)).view(np.uint8).reshape(len(a), -1); assert (a == a.astype(dt)).all(); return b.T.tobytes()

def pack(c):
    x = pd.concat([pd.read_parquet(MIN / f'{y}.parquet') for y in range(c['y'][0], c['y'][1] + 1)])
    x = x[(x.trade_date >= c['a']) & (x.trade_date <= c['b']) & x.session.isin(c['ses'])].copy(); x['exp'] = x.contract_date.map(EX); assert x.exp.notna().all() and x.trade_date.max() <= LAST
    x = x[['ts', 'trade_date', 'contract_date', 'exp', 'open', 'high', 'low', 'close', 'volume_x2']]; x['v'] = np.round(x.volume_x2 / 2)
    last = x.sort_values('ts').groupby(['trade_date', 'contract_date']).close.last(); P = 0
    if c['pre']:
        d = pd.concat([pd.read_parquet(DAY / f'TaiwanFuturesDaily/{y}.parquet') for y in range(c['pre'][0], c['pre'][1] + 1)]); d = d[(d.futures_id == 'TX') & (d.trading_session == 'position') & d.contract_date.astype(str).str.fullmatch(r'\d{6}') & (d.close > 0)].copy()
        d['trade_date'] = pd.to_datetime(d.date); d['exp'] = d.contract_date.map(EX); d = d[d.exp.notna()]; last = pd.concat([d.set_index(['trade_date', 'contract_date']).close, last]).astype(float)
        d['ts'] = d.trade_date + pd.Timedelta(minutes=525); d = d.rename(columns={'max': 'high', 'min': 'low', 'volume': 'v'}); x = pd.concat([d[['ts', 'trade_date', 'contract_date', 'exp', 'open', 'high', 'low', 'close', 'v']], x])
    h = x[x.exp > x.trade_date].groupby('trade_date').exp.min(); u = x[x.exp == x.trade_date.map(h)].sort_values('ts').reset_index(drop=True); assert not u.ts.duplicated().any()
    if c['pre']: P = int((u.trade_date < c['a']).sum()); assert P == u.trade_date[:P].nunique()
    days = list(u.trade_date.drop_duplicates()); hc = u.groupby('trade_date').contract_date.first(); F = [1.]
    for a, b in zip(days[:-1], days[1:]): F.append(F[-1] * (last[(a, hc[a])] / last[(a, hc[b])] if hc[a] != hc[b] else 1.))
    F = np.array(F) / F[-1]                # 最後一天＝真實價格，往前調整
    O, H, L, C = (u[k].to_numpy(float) for k in ('open', 'high', 'low', 'close')); V = u.v.to_numpy(float)
    assert all((q == np.round(q)).all() for q in (O, H, L, C)) and (H >= np.maximum(O, C)).all() and (L <= np.minimum(O, C)).all()
    t = (u.ts.astype('datetime64[s]').astype(np.int64) // 60).to_numpy(); dt = np.diff(t, prepend=t[0]); pc = np.r_[0, C[:-1]]
    raw = b''.join([planes(dt, '<u2'), planes(O - pc, '<i2'), planes(H - np.maximum(O, C), '<u2'), planes(np.minimum(O, C) - L, '<u2'), planes(C - O, '<i2'), planes(np.minimum(V, 2**32 - 1), '<u4')])
    st = u.trade_date.drop_duplicates().index.to_numpy(); ep = [int((a - pd.Timestamp(0)).days) for a in days]
    meta = dict(id=c['id'], name=c['name'], n=len(u), pre=P, t0=int(t[0]), days=ep, start=st.tolist(), con=[hc[a] for a in days], f=[round(float(q), 6) for q in F], flag=[(1 if a in MSET else 0) | (2 if a in WSET else 0) for a in days])
    z = base64.b64encode(gzip.compress(raw, 9)).decode(); print(c['id'], len(u), '根；', P, '天日K背景；', days[P].date(), '～', days[-1].date(), len(days) - P, '日；壓縮後', round(len(z) / 1e6, 1), 'MB；月結', sum(a in MSET for a in days[P:]), '週結', sum(a in WSET for a in days[P:]), '；換月係數最早', round(F[0], 4)); return meta, z

if __name__ == '__main__':
    parts = [pack(c) for c in SETS]; t = (HERE / 'template.html').read_text(encoding='utf-8'); assert t.count('/*DATA*/') == 1
    t = t.replace('/*DATA*/', 'const META=' + json.dumps([m for m, _ in parts], ensure_ascii=False, separators=(',', ':')) + ';')
    t = t.replace('<!--BLOBS-->', ''.join(f'<script type="text/plain" id="blob-{m["id"]}">{z}</script>' for m, z in parts)); f = OUT / '台指期看圖.html'; f.write_text(t, encoding='utf-8'); print('輸出', f, round(f.stat().st_size / 1e6, 1), 'MB')

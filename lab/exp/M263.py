# M-263：L-165 回檔的時期——與大盤多空轉換、持股整體性、固定月份（描述性；到 2024-12-31）。
# 執行：python lab/core/run.py M-263
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import L165
from L165 import END

DD_TH = -0.10; BAD_M = -0.05; NPERM = 10000


def load_l165():
    z = np.load(LAB / 'results' / 'L165' / 'series.npz')
    d = pd.to_datetime(z['dates'].astype('datetime64[D]')); i = list(z['names']).index('L165 主')
    return pd.Series(z['values'][:, i].astype(np.float64), index=d)


def episodes(r):
    eq = (1 + r).cumprod(); pk = eq.cummax(); dd = eq / pk - 1
    out = []; i = 0; idx = eq.index; n = len(eq)
    while i < n:
        if dd.iloc[i] < 0:
            j = i
            while j < n and dd.iloc[j] < 0: j += 1                     # j＝收復日（或結束）
            seg = dd.iloc[i:j]; tr = seg.idxmin()
            if seg.min() <= DD_TH:
                peak = idx[i - 1] if i > 0 else idx[0]
                out.append(dict(peak=peak, trough=tr, rec=idx[j] if j < n else None, depth=float(seg.min())))
            i = j
        else: i += 1
    return out


def flips(state):
    s = pd.Series(state); return (s & ~s.shift(1, fill_value=False)).to_numpy()


def main():
    B = Base(); S = L165.P1c(B); d = B.dates
    r = load_l165().loc[:END]
    D = d[(d >= r.index[0]) & (d <= END)]
    ix = pd.Series(np.asarray(B.get('TAIEX_P'), float), index=d).loc[D]
    trr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), float), index=d).loc[D]
    ST = {'S1 MA200': pd.Series(np.asarray(B.get('BELOW200'), bool), index=d).loc[D],
          'S2 多空點': pd.Series(np.asarray(B.get('BEAR_BULLLINE'), bool), index=d).loc[D]}
    FL = {k: pd.Series(flips(v.values), index=D) for k, v in ST.items()}
    r = r.reindex(D).fillna(0)
    L = ['# M-263：L-165 回檔的時期（大盤多空、持股整體性、固定月份；2005–2024）\n']

    # ---------- 一、回撤段與大盤 ----------
    E = episodes(r); pos = {t: k for k, t in enumerate(D)}
    L.append(f'## 一、回撤段（路徑平均淨值，前高回落 ≥ {-DD_TH:.0%}）與大盤\n')
    L.append('註：路徑平均淨值比單一路徑平滑，深度小於 L-165 報的中位數最大回撤（−27～−28%）。\n')
    L.append('| # | 前高 | 谷底 | 收復 | 深度 | 下跌天數 | 同期大盤 | S1 前高／谷底 | S1 轉空（距前高日） | S1 空頭占比 | S2 前高／谷底 | S2 轉空（距前高日） | S2 空頭占比 | 類型（S1） |')
    L.append('|' + '---|' * 14)
    base = {k: float(v.mean()) for k, v in ST.items()}
    stat = {k: dict(bear=[], flip=0, exp=0.0, days=0, beardays=0) for k in ST}
    rows = []
    for n_, e in enumerate(E, 1):
        a, b = pos[e['peak']], pos[e['trough']]; w0 = max(0, a - 20); ln = b - w0 + 1
        cells = []
        for k in ST:
            stt = ST[k].values; f = FL[k].values
            fi = np.nonzero(f[w0:b + 1])[0]
            first = (w0 + fi[0] - a) if len(fi) else None
            bf = float(stt[a:b + 1].mean())
            # 基準率：同長度窗口含轉空的機率
            cs = np.concatenate([[0], np.cumsum(f)]); m = len(f) - ln + 1
            pr = float(((cs[ln:ln + m] - cs[:m]) > 0).mean())
            stat[k]['bear'].append(bf); stat[k]['flip'] += int(len(fi) > 0); stat[k]['exp'] += pr
            stat[k]['days'] += b - a + 1; stat[k]['beardays'] += int(stt[a:b + 1].sum())
            cells += [f"{'空' if stt[a] else '多'}／{'空' if stt[b] else '多'}", '無' if first is None else f'{first:+d}', f'{bf:.0%}']
        typ = '空頭型' if stat['S1 MA200']['bear'][-1] >= 0.5 else ('多頭中回檔' if stat['S1 MA200']['bear'][-1] < 0.2 else '混合')
        ixr = ix.iloc[b] / ix.iloc[a] - 1
        rows.append(dict(n=n_, peak=e['peak'], trough=e['trough'], depth=e['depth'], typ=typ, ixr=ixr))
        rec = f"{e['rec']:%Y-%m-%d}" if e['rec'] is not None else '未收復'
        L.append(f"| {n_} | {e['peak']:%Y-%m-%d} | {e['trough']:%Y-%m-%d} | {rec} | {e['depth']:.1%} | {b - a} | {ixr:+.1%} | " + ' | '.join(cells) + f' | {typ} |')
    L.append('\n轉空欄：[前高 − 20 日, 谷底] 內第一次轉空，距前高的交易日數（負＝前高之前已轉空）。\n')
    J1 = {}
    L.append('| 狀態 | 全期空頭日占比 | 回撤段空頭日占比（合計） | 比值 | 含轉空段數 | 基準率期望段數 | 比值 | 判讀 |')
    L.append('|---|---|---|---|---|---|---|---|')
    for k in ST:
        s_ = stat[k]; pb = s_['beardays'] / max(s_['days'], 1); ra = pb / base[k]; rb = s_['flip'] / max(s_['exp'], 1e-9)
        a_ok, b_ok = ra >= 1.5, rb >= 1.5
        J1[k] = '有關' if a_ok and b_ok else ('部分相關' if a_ok or b_ok else '無關')
        L.append(f"| {k} | {base[k]:.0%} | {pb:.0%} | {ra:.2f} | {s_['flip']}／{len(E)} | {s_['exp']:.1f} | {rb:.2f} | **{J1[k]}** |")
    # 狀態條件報酬
    L.append('\n### 大盤狀態下 L-165 與大盤的表現（狀態＝前一日收盤，與實際交易可用資訊一致）\n')
    L.append('| 狀態 | 天數占比 | L-165 年化 | L-165 年化波動 | 大盤 TR 年化 | L-165 日勝率 |')
    L.append('|---|---|---|---|---|---|')
    for k, v in ST.items():
        prev = v.shift(1, fill_value=False)
        for nm, msk in (('多', ~prev), ('空', prev)):
            x = r[msk]; y = trr[msk]
            L.append(f"| {k} {nm} | {msk.mean():.0%} | {(1 + x).prod() ** (252 / len(x)) - 1:+.1%} | {x.std() * np.sqrt(252):.1%} | {(1 + y).prod() ** (252 / len(y)) - 1:+.1%} | {(x > 0).mean():.0%} |")
    # S1 持續空頭段
    L.append('\n### S1 持續空頭段（連續 ≥ 20 個交易日在 200 日線下）\n')
    L.append('| 起 | 迄 | 天數 | 大盤 | L-165 | L-165 段內最大回撤 |'); L.append('|---|---|---|---|---|---|')
    s1 = ST['S1 MA200'].values; i = 0
    while i < len(s1):
        if s1[i]:
            j = i
            while j < len(s1) and s1[j]: j += 1
            if j - i >= 20:
                seg = r.iloc[i:j]; eq = (1 + seg).cumprod(); mdd = float((eq / eq.cummax() - 1).min())
                L.append(f'| {D[i]:%Y-%m-%d} | {D[j - 1]:%Y-%m-%d} | {j - i} | {ix.iloc[j - 1] / ix.iloc[max(i - 1, 0)] - 1:+.1%} | {(1 + seg).prod() - 1:+.1%} | {mdd:.1%} |')
            i = j
        else: i += 1

    # ---------- 二、持股整體性（固定名單月報酬） ----------
    OA = np.asarray(B.get('OA'), np.float64); Cf = np.nan_to_num(np.asarray(B.get('CAff'), np.float64)); V = np.asarray(B.get('VALID'), bool)
    meta = B.P['meta']; ind = meta.set_index('security_key')['industry'].reindex(B.keys).fillna('?').to_numpy() if 'security_key' in meta else np.array(['?'] * B.N)
    TEND = S.TEND; rd = [t for t in S.rd if t + 1 < TEND]
    M = []; STK = []
    for k, t in enumerate(rd):
        c = S.cands(t, 20.0); i0 = t + 1
        i1 = rd[k + 1] + 1 if k + 1 < len(rd) else TEND - 1
        last_close = i1 == TEND - 1 and not (k + 1 < len(rd))
        tradable = V[i0] & (OA[i0] > 0); c = c[tradable[c]]
        n = len(c)
        if n == 0:
            M.append(dict(t=d[t], i0=i0, i1=i1, n=0, ret=0.0)); continue
        p0 = OA[i0, c]
        if last_close: p1 = Cf[i1, c]
        else:
            ok = V[i1, c] & (OA[i1, c] > 0); p1 = np.where(ok, OA[i1, c], Cf[i1 - 1, c])
        rs = p1 / p0 - 1; w = 1.0 / max(n, 10)
        # 日報酬相關（持有期內收盤）
        px = Cf[i0:i1, c]
        with np.errstate(all='ignore'):
            dr = px[1:] / px[:-1] - 1
            cm = np.corrcoef(dr.T) if dr.shape[0] > 3 and n > 1 else np.full((1, 1), np.nan)
        pc = float(np.nanmean(cm[np.triu_indices(n, 1)])) if n > 1 else np.nan
        loss = np.sort(np.minimum(rs, 0)); tot = -loss.sum()
        w3 = float(-loss[:3].sum() / tot) if tot > 0 else np.nan
        vc = pd.Series(ind[c]).value_counts()
        M.append(dict(t=d[t], i0=i0, i1=i1, n=n, ret=float(rs.sum() * w), neg=float((rs < 0).mean()), big=float((rs <= -0.10).mean()),
                      med=float(np.median(rs)), w3=w3, corr=pc, topind=float(vc.iloc[0] / n), topname=vc.index[0],
                      tr=float((1 + trr.iloc[pos[d[i0]]:pos[d[i1]] + 1]).prod() - 1) if d[i0] in pos and d[i1] in pos else np.nan))
        for j, x in zip(c, rs): STK.append((d[t], j, x, i0, i1))
    M = pd.DataFrame(M).set_index('t')
    # 一致性檢查：路徑平均同期報酬
    pr = []
    for t, m in M.iterrows():
        a, b = d[m.i0], d[m.i1]
        pr.append((1 + r.loc[a:b]).prod() - 1)
    M['path'] = pr
    cc = M[['ret', 'path']].corr().iloc[0, 1]
    L.append('\n## 二、持股整體性（固定名單月報酬，不含成本、不做隨機略過）\n')
    L.append(f'- 一致性檢查：名單月報酬與路徑平均同期報酬相關 **{cc:.2f}**（門檻 0.9）{"✓" if cc >= 0.9 else "✗ 未達，以下僅供參考"}。')
    L.append(f'- 月數 {len(M)}（持股 0 檔 {int((M.n == 0).sum())} 個月）；持股數中位數 {M.n[M.n > 0].median():.0f}。')
    Mm = M[M.n > 0]; bad = Mm[Mm.ret <= BAD_M]; ok = Mm[Mm.ret > BAD_M]
    L.append(f'- 回檔月（名單月報酬 ≤ {BAD_M:.0%}）：{len(bad)} 個月（{len(bad) / len(Mm):.0%}）。\n')
    cols = [('n', '持股數', '{:.0f}'), ('ret', '名單報酬', '{:+.1%}'), ('tr', '同期大盤', '{:+.1%}'), ('neg', '下跌占比', '{:.0%}'), ('big', '跌≥10%占比', '{:.0%}'),
            ('med', '個股中位數', '{:+.1%}'), ('w3', '最差3檔占虧損', '{:.0%}'), ('corr', '兩兩相關', '{:.2f}'), ('topind', '最大產業占比', '{:.0%}')]
    L.append('| 組 | ' + ' | '.join(c[1] for c in cols) + ' |'); L.append('|' + '---|' * (len(cols) + 1))
    for nm, g in (('回檔月（中位數）', bad), ('其餘月（中位數）', ok)):
        L.append(f'| {nm} | ' + ' | '.join(c[2].format(g[c[0]].median()) for c in cols) + ' |')
    nb, w3b = bad.neg.median(), bad.w3.median()
    J2 = '整體回檔' if nb >= 0.7 and w3b < 0.5 else ('少數股拖累' if nb < 0.55 or w3b >= 0.6 else '混合')
    L.append(f'\n- 判讀：回檔月下跌占比中位數 {nb:.0%}、最差 3 檔占虧損中位數 {w3b:.0%} → **{J2}**\n')
    L.append('### 每個回檔月\n')
    L.append('| 換股日 | 持股 | 名單報酬 | 同期大盤 | 下跌占比 | 跌≥10% | 最差3檔占虧損 | 兩兩相關 | 最大產業（占比；現行分類） | S1 換股日 |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for t, m in bad.iterrows():
        L.append(f"| {t:%Y-%m-%d} | {m.n:.0f} | {m.ret:+.1%} | {m.tr:+.1%} | {m.neg:.0%} | {m.big:.0%} | {m.w3:.0%} | {m['corr']:.2f} | {m.topname}（{m.topind:.0%}） | {'空' if ST['S1 MA200'].get(t, False) else '多'} |")
    # 回撤段層級
    L.append('\n### 回撤段層級：段內（前高 → 谷底）持有的每檔股票在重疊期間的報酬\n')
    L.append('| # | 前高 → 谷底 | 持股次數 | 下跌占比 | 跌≥10%占比 | 個股中位數 | 同期大盤 |'); L.append('|---|---|---|---|---|---|---|')
    for e, rw in zip(E, rows):
        a, b = pos[e['peak']], pos[e['trough']]; xs = []
        for (_, j, _, i0, i1) in STK:
            lo, hi = max(i0, d.get_loc(e['peak'])), min(i1, d.get_loc(e['trough']))
            if hi - lo < 3: continue
            p0 = Cf[lo, j]; p1 = Cf[hi, j]
            if p0 > 0: xs.append(p1 / p0 - 1)
        xs = np.array(xs)
        if len(xs): L.append(f"| {rw['n']} | {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {len(xs)} | {(xs < 0).mean():.0%} | {(xs <= -0.1).mean():.0%} | {np.median(xs):+.1%} | {rw['ixr']:+.1%} |")

    # ---------- 三、固定月份 ----------
    Mm = Mm.copy(); Mm['ex'] = Mm.ret - Mm.tr; Mm['mon'] = Mm.index.month; Mm['yr'] = Mm.index.year
    L.append('\n## 三、固定月份\n')
    L.append('### 依換股月份（持有約當月 11 日 → 次月 11 日）\n')
    L.append('| 換股月 | 年數 | 名單報酬平均 | 中位數 | 勝率 | ≤−5% 次數 | 超額平均 | 超額勝率 | 前半超額（2005–14） | 後半超額（2015–24） |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    G = Mm.groupby('mon')
    for mo, g in G:
        h1, h2 = g[g.yr <= 2014].ex.mean(), g[g.yr >= 2015].ex.mean()
        L.append(f'| {mo} | {len(g)} | {g.ret.mean():+.1%} | {g.ret.median():+.1%} | {(g.ret > 0).mean():.0%} | {(g.ret <= BAD_M).sum()} | {g.ex.mean():+.1%} | {(g.ex > 0).mean():.0%} | {h1:+.1%} | {h2:+.1%} |')
    act = G.ex.mean(); stat0 = act.min()
    rng = np.random.default_rng(263); exv = Mm.ex.values; lab = Mm.mon.values
    perm = np.empty(NPERM)
    for k in range(NPERM):
        sh = rng.permutation(lab); perm[k] = min(exv[sh == m].mean() for m in range(1, 13))
    pval = float((perm <= stat0).mean())
    worst = int(act.idxmin()); g = G.get_group(worst)
    cond = (g.ex.mean() < 0, (g.ex > 0).mean() <= 0.35, g[g.yr <= 2014].ex.mean() < 0 and g[g.yr >= 2015].ex.mean() < 0, pval < 0.05)
    J3 = '有固定回檔月' if all(cond) else '無固定月份'
    L.append(f'\n- 最差月份：{worst} 月（超額平均 {stat0:+.1%}、超額勝率 {(g.ex > 0).mean():.0%}）；置換檢定 p＝{pval:.3f}。條件（平均<0／勝率≤35%／前後半皆<0／p<0.05）：' + '／'.join('✓' if x else '✗' for x in cond) + f' → **{J3}**')
    # 日曆月（路徑平均）
    rm = r.groupby(r.index.to_period('M')).apply(lambda x: (1 + x).prod() - 1); tm = trr.groupby(trr.index.to_period('M')).apply(lambda x: (1 + x).prod() - 1)
    cal = pd.DataFrame({'s': rm, 'm': tm}); cal['mon'] = cal.index.month
    L.append('\n### 日曆月（路徑平均日報酬複利）\n')
    L.append('| 月 | L-165 平均 | 勝率 | ≤−5% 次數 | 大盤 TR 平均 | 超額平均 |'); L.append('|---|---|---|---|---|---|')
    for mo, g2 in cal.groupby('mon'):
        L.append(f'| {mo} | {g2.s.mean():+.1%} | {(g2.s > 0).mean():.0%} | {(g2.s <= BAD_M).sum()} | {g2.m.mean():+.1%} | {(g2.s - g2.m).mean():+.1%} |')
    pk = pd.Series([e['peak'].month for e in E]).value_counts().sort_index()
    L.append('\n- 回撤段前高所在月份：' + '、'.join(f'{m} 月 {c} 次' for m, c in pk.items()))

    # ---------- 總結 ----------
    head = f"一 S1 {J1['S1 MA200']}、S2 {J1['S2 多空點']}；二 {J2}（回檔月下跌占比 {nb:.0%}）；三 {J3}（最差 {worst} 月，p {pval:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    # 機器可讀補充（觀察用）
    L.append('\n### 附：回檔月 vs 其餘月的大盤狀態\n')
    s1t = ST['S1 MA200'].reindex(Mm.index).fillna(False); s2t = ST['S2 多空點'].reindex(Mm.index).fillna(False)
    for nm, s_ in (('S1', s1t), ('S2', s2t)):
        bb = s_[Mm.ret <= BAD_M].mean(); oo = s_[Mm.ret > BAD_M].mean()
        L.append(f'- 換股日 {nm} 為空頭的比例：回檔月 {bb:.0%}、其餘月 {oo:.0%}')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])

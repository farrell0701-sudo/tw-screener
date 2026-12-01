# L-167：L-165 ＋ 個股多空點出場／買回（N＝2 主、3 寬鬆、1 縮緊）。計 3 個變體。
# 執行：python lab/core/run.py L-167
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import evalu as E
import L165
from L165 import FEE, TAX, SLIP, SKIP, SEEDS, NP, END, SEGS, seg


def stock_line_below(B, n):
    """個股多空點：近 n 個月（含當月至今）盤中最高＋最低中點（還原價、有效 K 棒）；回傳收盤 < 線（無效日沿用前值）。"""
    f = LAB / 'cache' / f'L167_below{n}_{B.stamp}.npy'
    if f.exists(): return np.load(f)
    V = np.asarray(B.F['VALID'], bool)
    H = pd.DataFrame(np.where(V, np.asarray(B.F['HA'], np.float64), np.nan), index=B.dates)
    L = pd.DataFrame(np.where(V, np.asarray(B.F['LA'], np.float64), np.nan), index=B.dates)
    C = np.where(V, np.asarray(B.F['CA'], np.float64), np.nan)
    m = B.dates.to_period('M')
    hi = H.groupby(m).cummax(); lo = L.groupby(m).cummin()
    hi = hi.groupby(m).ffill(); lo = lo.groupby(m).ffill()
    if n > 1:
        Mh = H.groupby(m).max(); Ml = L.groupby(m).min()
        ph = Mh.shift(1).rolling(n - 1, min_periods=1).max().reindex(m).set_axis(B.dates)
        pl = Ml.shift(1).rolling(n - 1, min_periods=1).min().reindex(m).set_axis(B.dates)
        hi = np.fmax(hi, ph); lo = np.fmin(lo, pl)
    line = ((hi + lo) / 2).to_numpy()
    with np.errstate(invalid='ignore'): b = np.where(np.isfinite(C) & np.isfinite(line), C < line, np.nan)
    b = pd.DataFrame(b).ffill().fillna(0).to_numpy().astype(bool)
    np.save(f, b); return b


class StockGate(L165.P1c):
    def path(self, p, ver, seed_base, SB=None, mbear=None, mm=1.0):
        rng = np.random.default_rng(seed_base + p); s0 = self.t0 + p % 20; T = self.TEND
        RD = set(self.rd); N = self.N; OA, Cf, V, LV = self.OA, self.Cf, self.V, self.LASTV
        sh = np.zeros(N); full = np.zeros(N); cash = 1.0; eqp = 1.0; ret = np.zeros(T); ex = []; nexit = 0; state = False
        entry = {}; tr = []
        for i in range(s0, T):
            held = sh > 0; dl = (held | (full > 0)) & (i > LV)
            if dl.any():
                jj = np.nonzero(dl)[0]; cash += float((sh[jj] * Cf[LV[jj], jj]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[jj] = 0; full[jj] = 0
            tradable = V[i] & (OA[i] > 0); t = i - 1
            nb = bool(mbear[t]) if mbear is not None else False; mult = mm if nb else 1.0
            if t in RD:
                c = self.cands(t, ver); c = c[rng.random(len(c)) >= SKIP]
                px = np.where(tradable, OA[i], Cf[t]); held = sh > 0
                eq = cash + float((sh[held] * px[held]).sum())
                n = len(c); w = 1.0 / max(n, 10) if n else 0.0
                full = np.zeros(N)
                if n: full[c] = np.nan_to_num(w * eq / np.where(px[c] > 0, px[c], np.nan)); full[c[~tradable[c]]] = 0.0
            tgt = full * mult
            if SB is not None: tgt = np.where(SB[t], 0.0, tgt)
            keep = (sh > 0) & ~tradable; tgt[keep] = sh[keep]
            if nb != state: state = nb
            d = tgt - sh
            sell = (d < -1e-12) & tradable
            if sell.any():
                ext = sell & (tgt == 0) & (full > 0); nexit += int(ext.sum())
                cash += float((-d[sell] * OA[i, sell]).sum()) * (1 - SLIP) * (1 - FEE - TAX); sh[sell] = tgt[sell]
            buy = (d > 1e-12) & tradable
            if buy.any():
                cost = d[buy] * OA[i, buy] * (1 + SLIP) / (1 - FEE); tot = float(cost.sum()); sc = min(1.0, cash / tot) if tot > 0 else 0.0
                sh[buy] += d[buy] * sc; cash -= tot * sc
            held = sh > 0; pv = float((sh[held] * Cf[i, held]).sum()); eq = cash + pv
            ret[i] = eq / eqp - 1; eqp = eq; ex.append(pv / eq if eq > 0 else 0)
        yrs = (self.dates[T - 1] - self.dates[s0]).days / 365.25
        return pd.Series(ret[self.t0:T], index=self.dates[self.t0:T]), nexit / yrs, float(np.mean(ex))


def main():
    B = Base(); S = StockGate(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    SBs = {n: stock_line_below(B, n) for n in (1, 2, 3)}
    G2 = np.asarray(B.get('BEAR_BULLLINE'), bool)
    VER = {'L-165（無）': dict(), '個股 N=2（主）': dict(SB=SBs[2]), '個股 N=3 寬鬆': dict(SB=SBs[3]), '個股 N=1 縮緊': dict(SB=SBs[1]),
           '參考：大盤多空點 m=0.2': dict(mbear=G2, mm=0.2), '參考：個股 N=2 ＋ 大盤多空點 m=0.2': dict(SB=SBs[2], mbear=G2, mm=0.2)}
    RES = {}
    for nm, kw in VER.items():
        ps, xs, es = [], [], []
        for sb in SEEDS:
            for p in range(NP):
                r, x, e = S.path(p, 20.0, sb, **kw); ps.append(r); xs.append(x); es.append(e)
        RES[nm] = dict(paths=ps, exits=np.mean(xs), expo=np.mean(es))
    T = {nm: seg(r['paths'], trp) for nm, r in RES.items()}
    base = 'L-165（無）'
    L = ['# L-167：L-165 ＋ 個股多空點出場／買回（3 組種子 × 100 路徑中位數；到 2024-12-31）\n',
         '| 版本 | ' + ' | '.join(SEGS) + ' | 每年個股多空點出場 | 平均曝險 |', '|' + '---|' * (len(SEGS) + 3)]
    for nm, t in T.items():
        L.append(f'| {nm} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + f" | {RES[nm]['exits']:.0f} | {RES[nm]['expo']:.0%} |")
    L.append('\n格式：年化／最大回撤／Calmar。')
    mn = '個股 N=2（主）'; d = {s: T[mn].loc[s, 'Calmar'] - T[base].loc[s, 'Calmar'] for s in ('2016–20', '2021–24')}
    pv = E.boot_p(E.path_mean(RES[mn]['paths']), E.path_mean(RES[base]['paths']), lo='2016-01-01', hi='2024-12-31')
    dd = T[mn].loc['2005–15', '回撤'] - T[base].loc['2005–15', '回撤']
    pl = all(T[x].loc[s, 'Calmar'] >= T[base].loc[s, 'Calmar'] for x in ('個股 N=3 寬鬆', '個股 N=1 縮緊') for s in ('2016–20', '2021–24'))
    ok = all(v >= 0.15 for v in d.values()) and pv >= 0.8 and dd >= -0.05
    sd = []
    for k, sb in enumerate(SEEDS):
        sl = slice(k * NP, (k + 1) * NP); a, b = seg(RES[mn]['paths'][sl], trp), seg(RES[base]['paths'][sl], trp)
        sd.append('／'.join(f"{a.loc[s,'Calmar']-b.loc[s,'Calmar']:+.2f}" for s in ('2005–15', '2016–20', '2021–24')))
    L.append(f"\n## 判準（相對 L-165）\n- 主版本 N=2：Calmar 差 2016–20 {d['2016–20']:+.2f}、2021–24 {d['2021–24']:+.2f}；P {pv:.2f}；2005–15 回撤差 {dd:+.1%}；高原 {'不低於' if pl else '有低於'} L-165；"
             f"各種子（05–15／16–20／21–24）{'；'.join(sd)} → **{'通過' if ok and pl else ('通過但脆弱' if ok else '不通過')}**")
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = {nm: yr(E.path_mean(RES[nm]['paths'])) for nm in VER}
    L.append('\n## 年度報酬（路徑平均）\n\n| 年 | ' + ' | '.join(VER) + ' |\n|' + '---|' * (len(VER) + 1))
    L += [f'| {y} | ' + ' | '.join(f'{Y[k][y]:+.1%}' for k in VER) + ' |' for y in Y[base].index]
    return dict(summary='\n'.join(L) + '\n', headline=f"個股多空點 N=2 {'通過' if ok and pl else '不通過'}（Calmar 差 {d['2016–20']:+.2f}／{d['2021–24']:+.2f}，P {pv:.2f}）",
                series={k: E.path_mean(RES[k]['paths']) for k in VER}, n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])

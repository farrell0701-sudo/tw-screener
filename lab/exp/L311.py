# L-311：SP＋離高 ≤5% 整份名單，組合回測（單獨、和 X1 主候選各半）。判準見 registry_L.md L-311。
# L311_CHECK=1：只檢查名單、口徑與程式，不印任何績效（登記前用）
import os, sys, types
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
import engine, full
import evalu as E

START, END = '2007-01-01', '2024-11-24'; SEEDS = (1000, 2000, 3000); NP = 100; SIM = {}; SG = (('2007–15', 2007, 2015), ('2016–20', 2016, 2020), ('2021–24', 2021, 2024), ('全期', 2007, 2024)); SKIPY = (2013, 2014)
CRASH = (('2008-05-20', '2008-10-28'), ('2011-08-01', '2011-12-19'), ('2015-04-28', '2015-08-24'), ('2020-01-20', '2020-03-19'), ('2021-04-29', '2021-05-17'), ('2021-12-30', '2022-10-25'), ('2024-07-11', '2024-11-22'))


def sp_lists():
    """每月 a（次月 10 日前最後交易日）收盤定名單，排名在當日全部 U 內計算；定義同 M-497 C 組、O-170。回傳 {日索引: 名單}、日均額、資料物件。"""
    nd = LAB / 'workbench' / 'notes'; G = {'__file__': str(nd / 'rev_sp_decompose.py'), '__name__': 'l311'}; s = (nd / 'rev_sp_decompose.py').read_text(encoding='utf-8'); exec(s[:s.index('def res(a, b)')], G)
    U, DH, dt, rk, A2, y1, S12, LS, GP, dls, qi, d, X = (G[k] for k in ('U', 'DH', 'dt', 'rk', 'A2', 'y1', 'S12', 'LS', 'GP', 'dls', 'qi', 'd', 'X')); S_ = G['FT']['年增驚喜']; T = int(dt.searchsorted(pd.Timestamp(END), side='right')); o = {}
    for i in G['allm']:
        a = A2[i]
        if dt[a] < pd.Timestamp('2006-12-15') or a + 1 >= T: continue
        j = np.nonzero(U[a] & np.isfinite(y1[i]))[0]; k = max([q for q in range(len(qi)) if dls[q] <= dt[a]], default=-1); mv = S12[i, j] / np.exp(LS[i, j]); gp = rk(GP[k, j] / mv) if k >= 0 else np.full(len(j), np.nan)
        o[a] = j[(rk(rk(LS[i, j]) + gp) > .67) & (rk(S_[i, j]) > .67) & (DH[a, j] >= -.05)]
    return o, G['f_']('amt', n=20), d, X, dt


class SP(full.FullSim):
    LX = None; par = None
    def lists(self, t): c = self.LX[t]; return c if self.par is None else c[self.parity[c] == self.par]


def one(a):
    """(策略, 奇偶, 種子, 路徑, 滑價) → 日報酬、年換手、平均檔數、曝險"""
    st, par, sb, p, sl = a; s = SIM[st]; s.par, s.MINN, s.SLIP = par, 10 if par is None else 5, sl; i0 = int(s.dates.searchsorted(pd.Timestamp(START))); T = int(s.dates.searchsorted(pd.Timestamp(END), side='right')); s0 = i0 + p % 20
    A = full.Account(s, 1.0, s.SKIP, np.random.default_rng(sb + p)); r = np.zeros(T); m = np.zeros((T, 2)); tv = 0.0; q = 0
    for i in range(s0, T):
        r[i] = A.step(i, s0)
        while q < len(A.log): z = A.log[q]; q += 1; tv += z[3] * z[4] / A.eqp if z[1] == '買' else 0
        m[i] = (A.sh > 0).sum(), 1 - A.cash / A.eqp
    return r[i0:T], tv / ((T - s0) / 252), m[i0:T]


def met(r): n = np.concatenate([[1], np.cumprod(1 + r)]); d = (n / np.maximum.accumulate(n) - 1).min(); a = n[-1] ** (252 / len(r)) - 1; return a, d, a / -d if d < 0 else np.nan, r.mean() / r.std() * 252 ** .5


def mix(a, b, mo, cost):
    """各半，每月第一個交易日拉回 50／50，計移轉成本。"""
    ea, eb = np.log1p(a), np.log1p(b); st = np.r_[0, np.nonzero(np.diff(mo))[0] + 1, len(a)]; o = np.empty(len(a)); w = .5
    for u, v in zip(st[:-1], st[1:]):
        c = abs(w - .5) * cost; x, y = np.exp(np.cumsum(ea[u:v])), np.exp(np.cumsum(eb[u:v])); e = (1 - c) * .5 * (x + y); o[u:v] = np.r_[e[0], e[1:] / e[:-1]] - 1; w = x[-1] / (x[-1] + y[-1])
    return o


def main(np_=NP):
    chk = os.environ.get('L311_CHECK'); LX, AM, d, X0, dt = sp_lists(); B = X0.B; s = SP(engine.load_spec('x_dh5'), B); s.LX = LX; s.rd = sorted(LX); s.RD = set(s.rd); s.parity = np.asarray(d.parity); x = full.FullSim(engine.load_spec('x_dh5'), B); SIM.update(SP=s, X1=x); sl0 = x.SLIP; assert abs(sl0 - .003) < 1e-9 and s.EXE == x.EXE == 'E1b' and s.MINN == x.MINN == 10
    assert np.allclose(x.path(3, 1000, start=START, end=END)[0].to_numpy(), one(('X1', None, 1000, 3, sl0))[0]), 'X1 與原引擎不同'
    if chk:
        n = pd.Series({dt[a]: len(c) for a, c in LX.items()}); m = n[~n.index.year.isin(SKIPY) & (n.index < '2024-10-01')]; print('檢查：換股次數', len(n), '；排除 2013～2014 平均檔數', round(m.mean(), 1), '、<10 檔', int((m < 10).sum()), '／', len(m), '；2013～2014 平均', round(n[n.index.year.isin(SKIPY)].mean(), 1)); print('SP 換股日與 X1 換股日相差（交易日）', pd.Series([min((t - a for t in x.rd if t >= a), default=np.nan) for a in s.rd]).value_counts().to_dict()); r = one(('SP', None, 1000, 0, sl0)); print('路徑長度', len(r[0]), '；有限值', np.isfinite(r[0]).all(), '；平均檔數', round(r[2][:, 0].mean(), 1), '；曝險', round(r[2][:, 1].mean(), 2)); np_ = 2
    J = [(st, None, sb, p, sl0) for st in ('SP', 'X1') for sb in SEEDS for p in range(np_)] + [('SP', g, sb, p, sl0) for g in (0, 1) for sb in SEEDS for p in range(np_)] + [(st, None, 1000, p, sl) for st in ('SP', 'X1') for sl in (.005, .008) for p in range(np_)]
    sys.modules.setdefault(__name__, types.ModuleType(__name__)).one = one
    with Pool(2) as po: Z = dict(zip(J, po.imap(one, J, chunksize=4)))
    i0 = int(dt.searchsorted(pd.Timestamp(START))); ds = dt[i0:int(dt.searchsorted(pd.Timestamp(END), side='right'))]; Y = np.asarray(ds.year); mo = np.asarray(ds.to_period('M').astype('int64')); tr = np.asarray(d.taiex_tr, float); ix = (tr[1:] / tr[:-1] - 1)[i0 - 1:i0 - 1 + len(ds)]; cost = 2 * sl0 + .0017 + .003
    P = lambda st, g=None, sbs=SEEDS, sl=sl0: np.array([Z[st, g, sb, p, sl][0] for sb in sbs for p in range(np_)]); A = {'SP': P('SP'), 'X1': P('X1')}; A['各半'] = np.array([mix(a, b, mo, cost) for a, b in zip(A['SP'], A['X1'])]); med = lambda Q, a, b: np.median([met(r) for r in Q[:, (Y >= a) & (Y <= b)]], 0); M = {k: {n: med(Q, a, b) for n, a, b in SG} for k, Q in A.items()}; M['大盤'] = {n: np.array(met(ix[(Y >= a) & (Y <= b)])) for n, a, b in SG}
    yr = np.arange(2007, 2025); ya = lambda Q: np.array([np.median([np.prod(1 + r[Y == y]) - 1 for r in Q]) for y in yr]); YA = {k: ya(Q) for k, Q in A.items()}; YA['大盤'] = np.array([np.prod(1 + ix[Y == y]) - 1 for y in yr]); use = ~np.isin(yr, SKIPY); win = (YA['SP'] > YA['大盤'])
    cap = {}
    for nm, L_ in (('SP', [(a, LX[a]) for a in s.rd]), ('X1', [(t, x.lists(t)) for t in x.rd if pd.Timestamp(START) <= dt[t] <= pd.Timestamp(END)])):
        for sg, lo in (('2007–24', 2007), ('2021–24', 2021)): z = np.concatenate([1 / max(len(c), 10) / AM[t, c] for t, c in L_ if len(c) and dt[t].year >= lo]); z = z[np.isfinite(z)]; cap[nm, sg] = {f: [np.median(z * f), *np.percentile(z * f, [95, 99])] for f in (3e5, 1e6, 3e6, 1e7)}
    KS = ('2016–20', '2021–24'); C = lambda k, n: M[k][n][2]; ck = lambda z: '✓' if z else '✗'; j1 = all(C('SP', n) >= C('大盤', n) + .15 for n in KS); wr = win[use].mean(); j2 = wr >= .8; dm = {n: C('各半', n) - C('X1', n) for n in KS}; j3 = sum(dm.values()) > 0 and min(dm.values()) > -.05; di = {n: C('SP', n) - C('X1', n) for n in KS}; j4 = min(di.values()) > -.10; c99 = cap['SP', '2021–24'][3e6][2]; j5 = c99 <= .10; lim = 3e6 * .10 / c99; ok = j1 and j2 and (j3 or j4)
    if chk: print('程式跑完（績效不印）；鍵', list(M), list(cap)); return dict(summary='check', n_variants=0, headline='check')
    route = '、'.join(n for n, v in (('搭配用', j3), ('獨立策略', j4)) if v) or '無'; f3 = lambda v: '{:+.1%}／{:.1%}／{:.2f}'.format(*v[:3])
    out = [f'# L-311：SP＋離高 ≤5% 整份名單 組合回測\n\n**{"通過（" + route + "）" if ok else "不通過"}{"" if j5 or not ok else f"；容量限制：300 萬不過，單一帳戶上限約 {lim / 1e4:,.0f} 萬"}**\n', f'1. 贏大盤 Calmar ≥ +0.15：' + '、'.join(f'{n} {C("SP", n):.2f} vs {C("大盤", n):.2f}' for n in KS) + f' {ck(j1)}', f'2. 贏大盤的年度 {int(win[use].sum())}／{int(use.sum())}（{wr:.0%}，≥80%）{ck(j2)}', f'3. 搭配用：各半 − X1 ' + '、'.join(f'{n} {dm[n]:+.2f}' for n in KS) + f'，合計 {sum(dm.values()):+.2f}（合計 >0、單段 >−0.05）{ck(j3)}', f'4. 獨立策略：SP − X1 ' + '、'.join(f'{n} {di[n]:+.2f}' for n in KS) + f'（單段 >−0.10）{ck(j4)}', f'5. 容量 300 萬（2021–24 部位÷20 日均額 第 99 百分位）{c99:.1%}（≤10%）{ck(j5)}']
    out += ['\n## 績效（年化／最大回撤／Calmar，扣成本，300 路徑中位）', '| | ' + ' | '.join(n for n, *_ in SG) + ' | 全期夏普 | 年換手 | 檔數 | 曝險 |', '|' + '---|' * 9]; ex = lambda st, c: np.mean([Z[st, None, sb, p, sl0][1] if c == 1 else Z[st, None, sb, p, sl0][2][:, c].mean() for sb in SEEDS for p in range(np_)]) if c == 1 else np.mean([Z[st, None, sb, p, sl0][2][:, 0 if c == 2 else 1].mean() for sb in SEEDS for p in range(np_)])
    for k in ('SP', 'X1', '各半', '大盤'): out.append(f'| {k} | ' + ' | '.join(f3(M[k][n]) for n, *_ in SG) + f' | {M[k]["全期"][3]:.2f} | ' + (f'{ex(k, 1):.1f} 倍 | {ex(k, 2):.0f} | {ex(k, 3):.0%} |' if k in ('SP', 'X1') else '— | — | — |'))
    ep = {k: {n: np.mean([Z[k, None, 1000, p, sl0][2][(Y >= a) & (Y <= b), 1].mean() for p in range(np_)]) for n, a, b in SG} for k in ('SP', 'X1')}; out.append('\n- 曝險（各段）：' + '；'.join(f'{k} ' + '、'.join(f'{n} {v:.0%}' for n, v in ep[k].items()) for k in ep))
    sd = {sb: {k: {n: np.median([met(r)[2] for r in A[k][q * np_:(q + 1) * np_][:, (Y >= a) & (Y <= b)]]) for n, a, b in SG[1:3]} for k in ('SP', 'X1', '各半')} for q, sb in enumerate(SEEDS)}; out.append('- 三組種子（2016–20／2021–24）：各半 − X1 ' + '、'.join('／'.join(f'{sd[b]["各半"][n] - sd[b]["X1"][n]:+.2f}' for n in KS) for b in SEEDS) + '；SP − X1 ' + '、'.join('／'.join(f'{sd[b]["SP"][n] - sd[b]["X1"][n]:+.2f}' for n in KS) for b in SEEDS))
    out += ['\n## 逐年（路徑中位，%）', '| 年 | ' + ' | '.join(map(str, yr)) + ' |', '|' + '---|' * (len(yr) + 1)] + [f'| {k} | ' + ' | '.join(f'{v * 100:+.0f}' for v in YA[k]) + ' |' for k in ('SP', 'X1', '各半', '大盤')] + [f'- 含 2013～2014：SP 贏大盤 {int(win.sum())}／{len(yr)}；SP 勝 X1 {int((YA["SP"] > YA["X1"])[use].sum())}／{int(use.sum())}']
    lg = {k: np.log1p(Q).mean(0) for k, Q in A.items()}; lg['大盤'] = np.log1p(ix); rg = np.random.default_rng(311); y2 = np.arange(2016, 2025); W = rg.integers(0, 9, (5000, 9)); pb = lambda a, b: (lambda v: ((v[W].mean(1) > 0).mean(), v.mean()))(np.array([(lg[a] - lg[b])[Y == y].sum() for y in y2])); out.append('- 2016–24 年度抽樣（對數年差）：' + '、'.join(f'{a} − {b} {pb(a, b)[1]:+.1%}、P(>0) {pb(a, b)[0]:.0%}' for a, b in (('SP', '大盤'), ('SP', 'X1'), ('各半', 'X1'))))
    mm = {k: pd.Series(np.expm1(v), ds) for k, v in lg.items()}; m_ = pd.DataFrame({k: (1 + v).groupby(v.index.to_period('M')).prod() - 1 for k, v in mm.items()}); g = m_[~m_.index.year.isin(SKIPY)]; out.append(f'- 月報酬相關：SP–X1 {g.SP.corr(g.X1):.2f}、SP–大盤 {g.SP.corr(g["大盤"]):.2f}、X1–大盤 {g.X1.corr(g["大盤"]):.2f}；減大盤後 SP–X1 {(g.SP - g["大盤"]).corr(g.X1 - g["大盤"]):.2f}；日相關 SP–X1 {mm["SP"].corr(mm["X1"]):.2f}')
    out += ['\n## 急跌段（路徑中位累計）', '| 段 | SP | X1 | 各半 | 大盤 |', '|---|---|---|---|---|'] + [f'| {u}～{v} | ' + ' | '.join(f'{np.median(np.prod(1 + A[k][:, (ds >= u) & (ds <= v)], 1) - 1):+.0%}' for k in ('SP', 'X1', '各半')) + f' | {np.prod(1 + ix[(ds >= u) & (ds <= v)]) - 1:+.0%} |' for u, v in CRASH]
    out += ['\n## 容量（部位 ÷ 20 日均成交額，中位／95%／99%）', '| | 30 萬 | 100 萬 | 300 萬 | 1,000 萬 |', '|---|---|---|---|---|'] + [f'| {k} {sg} | ' + ' | '.join('／'.join(f'{z:.1%}' for z in v[f]) for f in (3e5, 1e6, 3e6, 1e7)) + ' |' for (k, sg), v in cap.items()]
    out += ['\n## 滑價敏感度（種子 1000）', '| | ' + ' | '.join(n for n, *_ in SG) + ' |', '|' + '---|' * 5] + [f'| {st} 每邊 {sl:.1%} | ' + ' | '.join(f3(med(P(st, None, (1000,), sl), a, b)) for n, a, b in SG) + ' |' for st in ('SP', 'X1') for sl in (.003, .005, .008)]
    out += ['\n## 奇偶（全部代碼名單切半、每檔最多 1/5）'] + [f'- {n}：' + '、'.join(f'{q} {f3(med(P("SP", g_), a, b))}' for q, a, b in SG) for n, g_ in (('偶數', 0), ('奇數', 1))]
    r_ = pd.Series(np.expm1(lg['SP']), ds).loc['2016':]; v_ = .26 ** 2 / 252; out.append('\n- DSR（2016–24，平均路徑，試驗間夏普標準差 0.26）：' + '、'.join(f'N={n} {E.dsr(r_, n, v_):.3f}' for n in (139, 873)))
    return dict(summary='\n'.join(out) + '\n', n_variants=1, headline=f'{"通過（" + route + "）" if ok else "不通過"} {"".join(map(ck, (j1, j2, j3, j4, j5)))}：SP Calmar ' + '／'.join(f'{C("SP", n):.2f}' for n in KS) + '、X1 ' + '／'.join(f'{C("X1", n):.2f}' for n in KS) + '、各半 ' + '／'.join(f'{C("各半", n):.2f}' for n in KS))


if __name__ == '__main__': print(main(int(sys.argv[1]) if len(sys.argv) > 1 else NP)['summary'])

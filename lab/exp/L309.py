# L-309：X1 主候選——剔除「驚喜低且公布期漲少」＋依波動分配資金。判準見 registry_L.md L-309。
import sys, inspect, textwrap, types
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
import engine, full
import evalu as E
from M494 import setup, score, weak

SEEDS = (1000, 2000, 3000); NP = 100; END = '2024-12-31'; SG = {'全期': ('2005-01-01', END), '2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–24': ('2021-01-01', END), '2016–24': ('2016-01-01', END)}
VAR = {'現行': None, '主版本': (.5, .025), '剔弱40%': (.4, .025), '剔弱60%': (.6, .025), '波動2.0%': (.5, .02), '波動3.0%': (.5, .03)}; SIM = {}
_src = textwrap.dedent(inspect.getsource(full.Account.step)); _old = 'w = np.full(n, 1.0 / max(n, s.MINN)) if n else np.zeros(0)'; assert _src.count(_old) == 1
_ns = dict(vars(full)); exec(_src.replace(_old, 'w = s.wt(t, c)'), _ns)                  # 只改目標權重一行


class Acc(full.Account): step = _ns['step']


class Sim(full.FullSim):
    par = None; rule = None
    def lists(self, t):
        k = (t, self.par, self.rule[0] if self.rule else None)
        if k not in self.LC:
            c = super().lists(t); c = c if self.par is None else c[self.parity[c] == self.par]
            if self.rule and len(c): a, b = score(self, self.dt, self.SUR, t, c); c = c[~weak(a, b, self.rule[0])]
            self.LC[k] = c
        return self.LC[k]
    def wt(self, t, c):
        n = len(c)
        if not n: return np.zeros(0)
        if self.rule is None: return np.full(n, 1.0 / max(n, self.MINN))
        k = np.minimum(1, self.rule[1] / np.clip(np.nan_to_num(self.ATR[t, c], nan=.03), .008, None)); return np.minimum(k / k.sum() * min(1, n / self.MINN), 1.25 / self.MINN)


def one(a):
    par, v, sb, p = a; s = SIM['s']; s.par, s.rule, s.MINN = par, VAR[v], 10 if par is None else 5; i0 = int(s.dates.searchsorted(pd.Timestamp(s.S['start']))); T = int(s.dates.searchsorted(pd.Timestamp(END), side='right')); s0 = i0 + p % 20
    A = Acc(s, 1.0, s.SKIP, np.random.default_rng(sb + p)); r = np.zeros(T); mx, ex, nn = [], [], []
    for i in range(s0, T):
        r[i] = A.step(i, s0)
        if i - 1 in s.RD and A.target: mx.append(A.target[2].max() if len(A.target[2]) else 0); ex.append(A.target[2].sum()); nn.append(len(A.target[1]))
    return r[i0:T], np.mean(mx), np.mean(ex), np.mean(nn)


def main(np_=NP, seeds=SEEDS, jobs=None):
    d, B, X0, dt, SUR, wb = setup(); s = Sim(engine.load_spec('x_dh5'), B); s.dt, s.SUR, s.LC = dt, SUR, {}; s.parity = np.asarray(d.parity)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): s.ATR = np.asarray(wb.f('atrp', n=20).a)
    SIM['s'] = s; assert np.allclose(X0.path(0, 1000, end=END)[0].to_numpy(), one((None, '現行', 1000, 0))[0]), '等權時與原引擎不同'
    J = [(None, v, sb, p) for v in VAR for sb in seeds for p in range(np_)] + [(par, v, sb, p) for par in (0, 1) for v in ('現行', '主版本') for sb in seeds for p in range(np_)]
    if jobs: J = J[:jobs]
    sys.modules.setdefault(__name__, types.ModuleType(__name__)).one = one
    with Pool(2) as po: R = dict(zip(J, po.imap(one, J, chunksize=10)))
    i0 = int(s.dates.searchsorted(pd.Timestamp(s.S['start']))); ds = s.dates[i0:int(s.dates.searchsorted(pd.Timestamp(END), side='right'))]; per = pd.DatetimeIndex(ds).to_period('M'); pid = np.unique(per.asi8, return_inverse=True)[1]
    PP = lambda par, v, sbs=seeds: [R[(par, v, sb, p)][0] for sb in sbs for p in range(np_)]; ser = lambda r: pd.Series(r, index=ds); met = lambda P, g: np.nanmedian(np.array([E.met(ser(r).loc[SG[g][0]:SG[g][1]])[:3] for r in P]), axis=0)
    def worst(P): o = []; [o.append(np.sort(np.exp(np.bincount(pid, np.log1p(r))) - 1)) for r in P]; o = np.array(o); return np.median(o[:, :12].mean(1)), np.median(o[:, 0])
    sh = lambda P: np.median([r.mean() / r.std() * 252 ** .5 for r in P]); NM = {None: '全部代碼', 0: '偶數（確認）', 1: '奇數（對照）'}; M, WM = {}, {}; out = ['', '']; ck = lambda z: '✓' if z else '✗'
    for par in (None, 0, 1):
        vs = VAR if par is None else ('現行', '主版本'); out += [f'\n## {NM[par]}（年化／最大回撤／Calmar，300 路徑中位）', '| 版本 | ' + ' | '.join(SG) + ' | 最差 5% 月平均（最差單月） | 夏普 | 檔數／曝險／最大單檔 |', '|' + '---|' * (len(SG) + 4)]
        for v in vs:
            P = PP(par, v); M[par, v] = {g: met(P, g) for g in SG}; WM[par, v] = worst(P); q = np.mean([R[(par, v, sb, p)][1:4] for sb in seeds for p in range(np_)], 0); out.append(f'| {v} | ' + ' | '.join('{:+.1%}／{:.1%}／{:.2f}'.format(*M[par, v][g]) for g in SG) + f' | {WM[par, v][0]:.2%}（{WM[par, v][1]:.1%}） | {sh(P):.2f} | {q[2]:.1f}／{q[1]:.0%}／{q[0]:.1%} |')
    dC = lambda par, v, g: M[par, v][g][2] - M[par, '現行'][g][2]; SP = ('2005–15', '2016–20', '2021–24'); jd = {}
    for par in (None, 0): jd[par] = [dC(par, '主版本', '全期') >= .15, all(dC(par, '主版本', g) > -.05 for g in SP), WM[par, '主版本'][0] >= WM[par, '現行'][0]]
    nb = [v for v in VAR if v not in ('現行', '主版本')]; j4 = all(dC(None, v, '全期') >= 0 for v in nb); ok = all(jd[None]) and all(jd[0]) and j4
    out[0] = f'# L-309：X1 剔弱＋依波動分配\n\n**{"全過 → 候選採用（須獨立複核與一致性檢查；L-186 期間不改規則）" if ok else "不通過、結案"}**\n'
    out[1] = '\n'.join(f'- {NM[par]}：①全期 ΔCalmar {dC(par, "主版本", "全期"):+.2f} {ck(jd[par][0])}　②單期 {"／".join(f"{dC(par, chr(20027) + chr(29256) + chr(26412), g):+.2f}" for g in SP)} {ck(jd[par][1])}　③最差 5% 月 {WM[par, "現行"][0]:.2%} → {WM[par, "主版本"][0]:.2%} {ck(jd[par][2])}' for par in (None, 0)) + f'\n- ④鄰居全期 ΔCalmar：{"、".join(f"{v} {dC(None, v, chr(20840) + chr(26399)):+.2f}" for v in nb)} {ck(j4)}'
    m = {v: ser(np.mean(PP(None, v), 0)) for v in VAR}; P_ = E.boot_p(m['主版本'], m['現行'], lo='2016-01-01', hi=END); sd = [''.join(ck(met(PP(None, '主版本', (sb,)), g)[2] > met(PP(None, '現行', (sb,)), g)[2]) for g in SP) for sb in seeds]; yy = np.asarray(ds.year) - 2005; W = np.array([np.bincount(np.random.default_rng(i).integers(0, 20, 20), minlength=20) for i in range(3000)]) / 20
    out += [f'\n## 參考（不影響判定）\n- 專案預設判準：2016–20 與 2021–24 ΔCalmar 皆 ≥ +0.15 {ck(all(dC(None, "主版本", g) >= .15 for g in SP[1:]))}；2016–24 bootstrap P {P_:.2f}（≥ 0.8 {ck(P_ >= .8)}）；三組種子（三段方向）{" ".join(sd)}']
    for par in (None, 0, 1): a, b = np.mean(PP(par, '主版本'), 0), np.mean(PP(par, '現行'), 0); dy = np.bincount(yy, np.log1p(a) - np.log1p(b), 20); z = W @ dy; out.append(f'- {NM[par]} 每年差（對數，點）{dy.mean() * 100:+.2f}（95% {np.percentile(z, 2.5) * 100:+.2f}～{np.percentile(z, 97.5) * 100:+.2f}），勝 {(dy > 0).sum()}／20 年')
    Y = pd.DataFrame({v: m[v].groupby(m[v].index.year).apply(lambda x: (np.prod(1 + x) - 1) * 100) for v in ('現行', '主版本')}).round(1); out += ['\n## 逐年 %（全部代碼、路徑平均）', Y.T.to_markdown()]
    var = .26 ** 2 / 252; out.append(f'\nDSR 主版本：全域 N=868 {E.dsr(m["主版本"], 868, var):.3f}')
    return dict(summary='\n'.join(out) + '\n', n_variants=5, headline=f'{"全過、候選採用" if ok else "不通過、結案"}：全部代碼 全期 ΔCalmar {dC(None, "主版本", "全期"):+.2f}（{"／".join(f"{dC(None, chr(20027) + chr(29256) + chr(26412), g):+.2f}" for g in SP)}）、偶數 {dC(0, "主版本", "全期"):+.2f}')


if __name__ == '__main__': print(main()['summary'])

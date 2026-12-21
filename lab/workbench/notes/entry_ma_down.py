# 觀察 O-100（奇數）：O-099 第二角度——T1、T2、X1 主候選實際進場時，股票在階梯內且 10／20 日均線下彎的比例與交易結果
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, wb
from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys); dates = pd.DatetimeIndex(d.dates); C = d.C
def per_valid(fn):
    out = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(np.isfinite(C[:, j]))[0]
        if len(ix) < 30: continue
        out[ix, j] = fn(pd.Series(C[ix, j])).to_numpy()
    return out
S = {(n, k): per_valid(lambda s, n=n, k=k: s.rolling(n).mean() / s.rolling(n).mean().shift(k) - 1) for n in (10, 20) for k in (1, 5)}
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP, nan=-99), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP, nan=99), [1.80, 2.50, 3.24, 4.26])
STAIR = np.zeros(C.shape, bool)
for a, b in [(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)]: STAIR |= (SI == a) & (AI == b)
F50 = wb._fwd(50); odd = d.parity == 1; END = pd.Timestamp('2024-08-31')
T = []
for spec, nm in (('x1', 'T2'), ('v41', 'T1')):
    s = RankSim(engine.load_spec(spec), B); kx = {c: i for i, c in enumerate(s.codes)}; seen = set()
    for p in range(20):
        for c_, d0, d1, w, ret, hold, why, st, lk in s.path(p)[1]:
            j = kx[c_]; t0 = dates.get_loc(d0)
            if (j, t0) in seen or d0 > END or not odd[j] or why == '期末未平倉': continue
            seen.add((j, t0)); T.append((nm, j, t0 - 1, ret, hold))
X = pd.read_pickle(LAB / 'cache/x1_mfe.pkl')
for r in X.itertuples(): T.append(('X1 主候選', int(r.j), int(r.e) - 1, float(r.M_r), int(r.M_h)))
D = pd.DataFrame(T, columns=['策略', 'j', 't', 'ret', 'hold'])
t_, j_ = D.t.to_numpy(), D.j.to_numpy()
D['stair'] = STAIR[t_, j_]
for k in (1, 5):
    a, b = S[(10, k)][t_, j_], S[(20, k)][t_, j_]
    D[f'g{k}'] = np.select([(a >= 0) & (b >= 0), (a < 0) & (b < 0)], ['都上彎', '都下彎'], '一條下彎')
    D.loc[~(np.isfinite(a) & np.isfinite(b)), f'g{k}'] = '無資料'
D['f50'] = F50[t_ + 0, j_] - .0077          # 訊號日 t → t+1 開盤進、50 日
D['yr'] = dates[D.t].year; D['期'] = np.where(D.yr <= 2015, '2005–15', '2016–24')
D['ltail'] = (D.ret <= -.15).astype(float); D['rtail'] = (D.ret >= .3).astype(float)
ORD = ['都上彎', '一條下彎', '都下彎']
rng = np.random.default_rng(9)
def ci(x, col, g1, g0='都上彎'):
    ys = x.yr.unique(); by = {y: x[x.yr == y] for y in ys}; bs = []
    for _ in range(400):
        z = pd.concat([by[y] for y in rng.choice(ys, len(ys))]); bs.append(z[z[col] == g1].ret.mean() - z[z[col] == g0].ret.mean())
    return np.nanquantile(bs, [.025, .975])
out = ['# O-100 O-099 第二角度：T1／T2／X1 主候選實際進場 × 階梯 × 10／20 日均線方向（奇數、進場 2005～2024-08；實際交易淨報酬＝各策略原出場、扣成本；左尾 ≤−15%、右尾 ≥+30%；T1／T2 為 20 路徑去重交易）\n']
for nm, g in D.groupby('策略', sort=False):
    out.append(f'\n## {nm}（{len(g):,} 筆；在階梯內 {g.stair.mean():.0%}；平均淨 {g.ret.mean():+.2%}、持有 {g.hold.mean():.0f} 日）')
    for k in (1, 5):
        col = f'g{k}'; rows = []
        for scope, x in (('全部進場', g), ('階梯內進場', g[g.stair]), ('階梯外進場', g[~g.stair])):
            for gg in ORD:
                z = x[x[col] == gg]
                if len(z) == 0: continue
                r = {'範圍': scope, '均線': gg, '筆數': len(z), '占該範圍': len(z) / len(x), '每筆淨': z.ret.mean(), '中位': z.ret.median(), '左尾': z.ltail.mean(), '右尾': z.rtail.mean(), '50日淨': z.f50.mean(),
                     '2005–15': z[z.期 == '2005–15'].ret.mean(), '2016–24': z[z.期 == '2016–24'].ret.mean()}
                if gg == '都下彎' and len(z) >= 20:
                    lo, hi = ci(x, col, '都下彎'); r['差 vs 都上彎'] = f'{z.ret.mean() - x[x[col] == "都上彎"].ret.mean():+.2%}（{lo:+.1%}～{hi:+.1%}）'
                rows.append(r)
        out.append(f'\n### 均線比 {k} 天前（{"今天比昨天" if k == 1 else "5 日"}）\n' + pd.DataFrame(rows).to_markdown(index=False, floatfmt='.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_進場均線下彎.md', 'w').write(txt)

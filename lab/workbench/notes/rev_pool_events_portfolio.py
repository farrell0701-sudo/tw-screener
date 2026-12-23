# 觀察 O-124（奇數）：營收池・貼高的三種突破——①發生時點是否擠在換股前後；②用 T1／T2 出場做成 5 檔子策略，和 X1 搭配能否穩定波動。逐日引擎＝lab/kit/rank.py。
import copy
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_hold_near_high.py'; s_ = f_.read_text(encoding='utf-8'); exec(s_[:s_.index('# --- 一、逐檔')])
import rank
from M490 import Half
EV1, EV2 = (np.asarray(B.F[k], bool) for k in ('EV1', 'EV2')); C_ = d.C; hh = pd.DataFrame(C_).rolling(20, min_periods=15).max().shift(1).to_numpy(); T0, T9 = rd[st0], int(dates.searchsorted(pd.Timestamp('2024-11-24'), 'right')); RD = np.array(rd); idx = np.searchsorted(RD, np.arange(T9), 'right') - 1
P = np.zeros((T9, d.N), bool)
for t in range(T0, T9): P[t] = SGo[idx[t]] & V[t] & (DH[t] >= -.05)                         # 營收池・貼高（每日）
E = {'布林突破': P & EV1[:T9], '整理突破': P & EV2[:T9], '一般 20 日新高': P & (C_ > hh)[:T9] & ~EV1[:T9] & ~EV2[:T9]}
def first(M, cd=20):
    o = np.zeros_like(M); L = np.full(d.N, -999)
    for t in range(T0, T9): j = np.nonzero(M[t])[0]; j = j[t - L[j] >= cd]; o[t, j] = True; L[j] = t
    return o
F = {k: first(v) for k, v in E.items()}
day = np.array([t - RD[idx[t]] if idx[t] >= 0 else -1 for t in range(T9)]); dom = np.array([x.day for x in dates[:T9]]); bins = [(0, 2), (3, 5), (6, 10), (11, 15), (16, 30)]
print('一、發生時點：換股後第幾個交易日（0＝換股日）；發生率＝事件數 ÷ 當時貼高的營收股數'); W = np.zeros(T9, bool); W[T0:] = True
print('貼高營收股・日 占比：', [f'{P[W & (day >= a) & (day <= b)].sum() / P.sum():.0%}' for a, b in bins], '（', [f'{a}～{b}日' for a, b in bins], '）')
for k, v in F.items(): c = v.sum(1); print(f'{k}：{c.sum()} 筆；占比', [f'{c[W & (day >= a) & (day <= b)].sum() / c.sum():.0%}' for a, b in bins], '發生率', [f'{c[W & (day >= a) & (day <= b)].sum() / P[W & (day >= a) & (day <= b)].sum():.1%}' for a, b in bins], '；日曆 1–10／11–20／21–31 日', [f'{c[W & (dom >= a) & (dom <= b)].sum() / c.sum():.0%}' for a, b in ((1, 10), (11, 20), (21, 31))], f'；同檔 ±5 日內有另一種事件 —')
A3 = [F[k] for k in F]; ov = lambda a, b: np.mean([b[max(t - 5, 0):t + 6, j].any() for t, j in zip(*np.nonzero(a))]); print('同檔 5 日內重疊：布林→整理', f'{ov(A3[0], E["整理突破"]):.0%}', '整理→布林', f'{ov(A3[1], E["布林突破"]):.0%}', '布林→一般', f'{ov(A3[0], E["一般 20 日新高"]):.0%}'); ne = sum(a.sum(1) for a in A3)[T0:]; print(f'三種合計沒有任何事件的交易日 {np.mean(ne == 0):.0%}')
# --- 二、組合
sp1, sp2 = engine.load_spec('v41'), engine.load_spec('x1'); PAR = d.parity; X = Half(dict(engine.load_spec('x_dh5'), weight={'kind': 'equal_min_n', 'min_n': 5}), B); X.par, X.PAR = 1, PAR; ds = dates[T0:T9]; NP = 20
rx = pd.concat([X.path(p, 1000)[0] for p in range(NP)], axis=1).fillna(0).mean(axis=1).reindex(ds).fillna(0).to_numpy()
rng2 = np.random.default_rng(11)
def sim(M, ex):
    s = copy.deepcopy(sp1 if ex != 'T2' else sp2); s['portfolio'] = {'slots': 5, 'daily_drop': .2}; s['costs'] = {'fee': .00085, 'tax': .003, 'slip': .003}; s['start'] = '2005-01-11'
    if ex == '20': s['exits'] = [{'kind': 'max_hold', 'days': 20, 'why': '20日'}]; s['entry_block'] = None
    q = rank.RankSim(s, B); K_ = np.full((len(dates), d.N), np.nan, np.float32); m = np.nonzero(M); K_[m] = rng2.random(len(m[0])); q.RK = K_; R, e, tr = [], [], []
    for p in range(NP): o = q.path(p, end=T9); r = o[0] if isinstance(o[0], pd.Series) else pd.Series(o[0], index=dates); R.append(r.reindex(ds).fillna(0).to_numpy()); e.append(pd.Series(np.asarray(o[2], float)[:len(dates)] if not isinstance(o[2], pd.Series) else o[2].reindex(dates).to_numpy(), index=dates).reindex(ds).fillna(0).to_numpy()); tr += o[1]
    return np.mean(R, 0), np.mean(e, 0), tr
ex1 = np.asarray(ds < pd.Timestamp('2016-01-01')); mo = ds.to_period('M')
def S_(r):
    o = []
    for q in (ex1, ~ex1): z = r[q]; w = np.cumprod(1 + z); g = w[-1] ** (252 / len(z)) - 1; dd = (w / np.maximum.accumulate(np.r_[1, w])[1:] - 1).min(); o += [g, dd, g / -dd, z.std() * 252 ** .5]
    return o
fm = lambda o: f'{o[0]:.1%}／{o[1]:.1%}／{o[2]:.2f}（波動 {o[3]:.0%}）｜{o[4]:.1%}／{o[5]:.1%}／{o[6]:.2f}（{o[7]:.0%}）'
def mix(a, b, w):                                                                # 每月再平衡
    o = np.zeros(len(a)); va, vb = w, 1 - w; last_ = None
    for t in range(len(a)):
        if last_ is not None and mo[t] != last_: s = va + vb; va, vb = s * w, s * (1 - w)
        s0 = va + vb; va *= 1 + a[t]; vb *= 1 + b[t]; o[t] = (va + vb) / s0 - 1; last_ = mo[t]
    return o
mr = lambda r: pd.Series(np.log1p(r)).groupby(mo).sum(); wx = np.cumprod(1 + rx); bad = mr(rx) <= mr(rx).quantile(.1)
print('\n二、年化／回撤／Calmar（2005–15｜2016–24/11）；20 條路徑平均、奇數'); print('X1 單獨', fm(S_(rx)))
print('X1 70%＋現金 30%', fm(S_(mix(rx, np.zeros(len(rx)), .7)))); SR = {}
t1o = engine.make_sim('v41', B); z = [t1o.path(p) for p in range(NP)]; r1 = np.mean([(q[0] if isinstance(q[0], pd.Series) else pd.Series(q[0], index=dates)).reindex(ds).fillna(0).to_numpy() for q in z], 0); SR['現有 T1（全部代碼、4 檔）'] = (r1, None, None)
base = {**F, '三種合併': first(E['布林突破'] | E['整理突破'] | E['一般 20 日新高'])}; av = base['三種合併'].sum(1).mean(); RD_ = np.zeros_like(P); rg = np.random.default_rng(7); pr = base['三種合併'].sum() / P.sum(); RD_ = P & (rg.random(P.shape) < pr); base['對照：隨機挑貼高營收股'] = RD_
for ex in ('T1', 'T2', '20'):
    for k, M in base.items(): SR[f'{k}・{dict(T1="T1 出場", T2="移動停損", **{"20": "抱 20 日"})[ex]}'] = sim(M, ex)
rows = []
for k, (r, e, tr) in SR.items():
    a = np.corrcoef(r, rx)[0, 1]; b = mr(r).corr(mr(rx)); t = '' if not tr else f'持股 {e.mean():.0%}、每筆 {np.mean([q[4] for q in tr]):+.1%}、抱 {np.mean([q[5] for q in tr]):.0f} 日'
    m7 = S_(mix(rx, r, .7)); m5 = S_(mix(rx, r, .5)); print(f'\n{k}\n   單獨 {fm(S_(r))}；{t}\n   與 X1 日／月相關 {a:.2f}／{b:.2f}；X1 最差 10% 月份：本策略 {np.expm1(mr(r)[bad].mean()):+.1%}（X1 {np.expm1(mr(rx)[bad].mean()):+.1%}）\n   X1 70%＋它 30%：{fm(m7)}\n   X1 50%＋它 50%：{fm(m5)}')
print('\n三、在 X1＋現有 T1 之外再加'); t1 = SR['現有 T1（全部代碼、4 檔）'][0]
def mix3(rs, ws):
    o = np.zeros(len(rx)); v = np.array(ws, float); l_ = None
    for t in range(len(rx)):
        if l_ is not None and mo[t] != l_: v = v.sum() * np.array(ws)
        s0 = v.sum(); v = v * (1 + np.array([r[t] for r in rs])); o[t] = v.sum() / s0 - 1; l_ = mo[t]
    return o
print('X1 50＋T1 50', fm(S_(mix3([rx, t1], [.5, .5])))); print('X1 60＋T1 40', fm(S_(mix3([rx, t1], [.6, .4]))))
for k in ('布林突破・T1 出場', '整理突破・T1 出場', '三種合併・T1 出場', '布林突破・移動停損', '對照：隨機挑貼高營收股・T1 出場'): r = SR[k][0]; print(f'X1 50＋T1 25＋{k} 25', fm(S_(mix3([rx, t1, r], [.5, .25, .25]))), f'；與 T1 日／月相關 {np.corrcoef(r, t1)[0, 1]:.2f}／{mr(r).corr(mr(t1)):.2f}')
yy = np.asarray(ds.year); r = SR['布林突破・T1 出場'][0]; q = SR['對照：隨機挑貼高營收股・T1 出場'][0]; an = lambda z: {int(y): round(float(np.prod(1 + z[yy == y]) - 1) * 100) for y in np.unique(yy)}; print('\n逐年 %：X1', an(rx)); print('布林・T1 出場', an(r)); print('隨機・T1 出場', an(q)); print('現有 T1', an(t1))
# 不確定性：季區塊重抽，50/50 組合 Calmar 的差
qb = np.arange(len(rx)) // 60; nq = qb.max() + 1; g9 = np.random.default_rng(3)
def boot(a, b, per_, n_=1000):
    z = np.nonzero(per_)[0]; bl = np.unique(qb[z]); o = []
    for _ in range(n_): i = np.concatenate([np.nonzero(qb == k)[0] for k in g9.choice(bl, len(bl))]); c = lambda r: (lambda w: (w[-1] ** (252 / len(w)) - 1) / -min((w / np.maximum.accumulate(w) - 1).min(), -1e-9))(np.cumprod(1 + r[i])); o.append(c(a) - c(b))
    return f'{np.mean(np.array(o) > 0):.0%}'
for nm, a, b in (('X1＋布林T1出場 vs X1 單獨', mix(rx, r, .5), rx), ('X1＋布林T1出場 vs X1＋隨機T1出場', mix(rx, r, .5), mix(rx, q, .5)), ('X1＋布林T1出場 vs X1＋現有 T1', mix(rx, r, .5), mix(rx, t1, .5)), ('X1＋T1＋布林 vs X1＋T1', mix3([rx, t1, r], [.5, .25, .25]), mix(rx, t1, .5))): print(nm, 'Calmar 較高的機率 2005–15', boot(a, b, ex1), '、2016–24', boot(a, b, ~ex1))

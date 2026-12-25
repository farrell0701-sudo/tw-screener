# 觀察 O-145（奇數）：X1 主候選在換股後第 15 個交易日先賣、現金等到下次換股（使用者同意；由 O-144 第⑥項而來）
# 事前寫定：
#   主版本＝換股日隔日開盤買、抱第 1～15 日、第 16 日開盤全賣；名單、權重 1／max(n,5)、來回 1.07% 同 O-133；下期續選者也重買重付
#   標準（全過才算值得測）：①兩期 ΔCalmar 都 ≥ +0.15 ②兩期都勝過「現行縮到同曝險」≥ +0.15 ③第 13、17 日同方向（兩期 ΔCalmar > 0）④季區塊抽樣 Calmar 較高機率兩期都 ≥ 80%
#   對照：賣出日 8～20 全掃；不扣多付成本；同樣天數改在其他時段空手（用現行日報酬遮掉、不扣成本）；只賣第 15 日收盤已離 250 日高 >5% 者
#   資料：奇數、2005-03～2024-11-24；2024-11-25 以後不看
from pathlib import Path
f0 = Path(__file__).resolve().parent / 'x1_timing_sensitivity.py'; s0 = f0.read_text(encoding='utf-8'); exec(s0[:s0.index("ms = sorted(")])
EX = [e for e in shift(1) if S0 <= e < CUTI]; HI = pd.DataFrame(np.where(X.V, X.Cf, np.nan)).rolling(250, min_periods=200).max().to_numpy(); ALL = np.ones(A1 - A0, bool)
def run2(h=None, cond=None, extra=True):
    """h＝第 h 日收盤後、次日開盤賣；cond(t, j)＝只賣符合者；extra=False＝下期續選者不付重買成本（只看訊號價值）。"""
    r = np.ones(len(dt)); w0 = {}; ex_ = []; reb = []
    for i, e in enumerate(EX):
        nxt = EX[i + 1] if i + 1 < len(EX) else CUTI - 1; j = lst(e - 1); j = j[X.V[e, j] & (X.OA[e, j] > 0) & ~X.LU[e, j]]; n = len(j); w = 1 / max(n, MN); s = nxt if h is None else min(nxt, e + h)
        nx = lst(EX[i + 1] - 1) if i + 1 < len(EX) else np.zeros(0, int); d_ = dict.fromkeys(j.tolist(), w); ch = sum(abs(d_.get(k, 0) - w0.get(k, 0)) for k in d_.keys() | w0.keys()); V0 = np.empty(nxt - e + 1); V0[0] = 1.; o = X.OA[e, j]
        out = np.full(n, nxt); 
        if s < nxt and n: out = np.where(cond(s - 1, j) if cond else np.ones(n, bool), s, nxt)
        val = np.empty((nxt - e, n)); opx = lambda t, k: np.where(X.OA[t, k] > 0, X.OA[t, k], X.Cf[t, k])
        for q in range(n):
            p = X.Cf[e:nxt, j[q]] / o[q]; 
            if out[q] < nxt: c = C1 if extra or j[q] not in nx else 0; p = p.copy(); p[out[q] - e:] = opx(out[q], j[q]) / o[q] * (1 - c)
            val[:, q] = p
        v = 1 - n * w + w * val.sum(1) if n else np.ones(nxt - e); r[e] *= 1 - ch * C1; r[e:nxt] *= v / np.r_[1, v[:-1]]
        end = np.where(out < nxt, val[-1] if n else 0, opx(nxt, j) / o) if n else np.zeros(0); ve = 1 - n * w + w * end.sum(); r[nxt] *= ve / v[-1]
        w0 = {int(k): w * x / ve for k, x, z in zip(j, end, out) if z == nxt or (not extra and k in nx)}
        a = np.zeros(nxt - e); 
        for q in range(n): a[:out[q] - e] += w
        ex_ += a.tolist(); reb.append((n, np.isin(j[out < nxt], nx).sum(), (out < nxt).sum()))
    return r[A0:A1] - 1, np.mean(ex_), np.array(reb)
b0, x0, _ = run2(); assert np.allclose(b0, run(shift(1))[0]) and np.allclose(run2(15)[0], run(shift(1), hold=15)[0], atol=2e-4), '與 O-133 的模擬不同'
qb = np.arange(len(b0)) // 60; g9 = np.random.default_rng(3); cal_ = lambda z: met(z, np.ones(len(z), bool))[2]
def pb(a, b, k): bl = np.unique(qb[k]); ii = [np.nonzero((qb == q) & k)[0] for q in bl]; return np.mean([(lambda i: cal_(a[i]) > cal_(b[i]))(np.concatenate([ii[q] for q in g9.integers(0, len(bl), len(bl))])) for _ in range(1000)])
wm = lambda r: (lambda s: np.sort(s)[:max(1, len(s) // 20)].mean())(pd.Series(1 + r).groupby(cal.to_period('M')).prod().to_numpy() - 1)
def show(nm, r, x): a, b = met(r, E_), met(r, ~E_); z = b0 * x / x0; print(f'{nm}：{fm(a)}｜{fm(b)}；曝險 {x:.0%}；ΔCalmar {a[2] - B0[0]:+.2f}｜{b[2] - B0[1]:+.2f}；同曝險現行 {met(z, E_)[2]:.2f}｜{met(z, ~E_)[2]:.2f}；每年 − 現行 {yd(r, b0)}；最差 5% 月 {wm(r):.1%}'); return a, b, z
B0 = met(b0, E_)[2], met(b0, ~E_)[2]; print('年化／最大回撤／Calmar，2005-03～2015｜2016～2024-11'); show('現行', b0, x0)
print('\n一、主版本'); r15, x15, q15 = run2(15); a, b, z = show('第 15 日後全賣', r15, x15); print(f'   第 15 日賣掉後，下期又重買的比例 {q15[:, 1].sum() / q15[:, 2].sum():.0%}；Calmar 較高機率 vs 現行 {pb(r15, b0, E_):.0%}｜{pb(r15, b0, ~E_):.0%}、vs 同曝險現行 {pb(r15, z, E_):.0%}｜{pb(r15, z, ~E_):.0%}')
rn_, xn, _ = run2(15, extra=False); show('   若續選者不必多付成本（只看訊號）', rn_, xn)
print('\n二、賣出日全掃（全賣）'); 
for h in range(8, 21): r, x, _ = run2(h); show(f'第 {h} 日', r, x)
print('\n三、第 h 日只賣已離高 >5% 者'); off = lambda t, j: ~(X.Cf[t, j] / HI[t, j] - 1 >= -.05)
for h in (10, 13, 15, 17): r, x, q = run2(h, off); a_, b_, z_ = show(f'第 {h} 日', r, x); print(f'   賣掉 {q[:, 2].sum() / q[:, 0].sum():.0%} 的持股、其中下期又買回 {q[:, 1].sum() / max(q[:, 2].sum(), 1):.0%}' + (f'；Calmar 較高機率 {pb(r, b0, E_):.0%}｜{pb(r, b0, ~E_):.0%}' if h == 15 else ''))
print('\n四、同樣天數改在別的時段空手（不扣額外成本，只看哪段最沒用；空手 5 日）'); pos = np.full(len(dt), 0)
for i, e in enumerate(EX): pos[e:(EX[i + 1] if i + 1 < len(EX) else CUTI)] = np.arange(1, (EX[i + 1] if i + 1 < len(EX) else CUTI) - e + 1)
pos = pos[A0:A1]
for s in range(1, 18): k = (pos >= s) & (pos < s + 5); r = np.where(k, 0, b0); a, b = met(r, E_), met(r, ~E_); print(f'第 {s}～{s + 4} 日空手：Calmar {a[2]:.2f}｜{b[2]:.2f}、年化 {a[0]:+.1%}｜{b[0]:+.1%}')
k = pos >= 16; print(f'第 16 日起空手（主版本，不扣成本）：Calmar {met(np.where(k, 0, b0), E_)[2]:.2f}｜{met(np.where(k, 0, b0), ~E_)[2]:.2f}；現行在這段的平均 {b0[k & E_].mean() * 1e4:+.0f}／{b0[k & ~E_].mean() * 1e4:+.0f} bp／日（占 {k.mean():.0%} 的天數），標準差 {b0[k].std() * 1e4:.0f} vs 其他 {b0[~k].std() * 1e4:.0f} bp')
yb = lambda r: pd.Series(1 + r).groupby(yc).prod() - 1; Y = pd.DataFrame({'現行': yb(b0), '15 日賣': yb(r15)}) * 100; Y['差'] = Y['15 日賣'] - Y['現行']; print('\n五、逐年 %'); print(Y.round(0).astype(int).T.to_string())

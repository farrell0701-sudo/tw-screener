# M-401：策略二出場機制重開——停利點描述（奇數）、事前規則選定、偶數確認。觸發與進場同 M-400 E0。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M400 import rev_yoy

FEE, TAX, SLIP = 0.00085, 0.003, 0.0015; NB = 2000
AS = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, None]; NS = [10, 20]


class Env:
    def __init__(self):
        B = Base(); self.d = d = pd.DatetimeIndex(B.dates); self.T = T = len(d); self.sid = np.asarray(B.sid).astype(str)
        fs = full.FullSim(engine.load_spec('x_dh5'), B)
        self.U, self.V, self.OA, self.LU, self.LD, self.OS = fs.U, fs.V, fs.OA, fs.LU, fs.LD, fs.OS
        self.CA = np.asarray(B.get('CAff'), np.float64); self.HA = np.asarray(B.F['HA'], np.float64)
        AMT = np.asarray(B.P['AMT'], np.float64); AMT = np.where(self.V, AMT, np.nan)
        tp = pd.Series(np.asarray(B.get('TAIEX_P'), np.float64), index=d); yoy = rev_yoy(B)
        a60 = pd.DataFrame(AMT).rolling(60, min_periods=40).mean().to_numpy(); a20p = pd.DataFrame(AMT).rolling(20, min_periods=15).mean().shift(5).to_numpy()
        mx5 = pd.DataFrame(AMT).rolling(5, min_periods=3).max().to_numpy(); r5 = np.full(self.CA.shape, np.nan)
        with np.errstate(all='ignore'): r5[5:] = self.CA[5:] / self.CA[:-5] - 1
        m5 = (tp / tp.shift(5) - 1).to_numpy()
        I0, I1 = int(d.searchsorted(pd.Timestamp('2005-01-01'))), int(d.searchsorted(pd.Timestamp('2015-12-31'), side='right')); self.I1 = I1
        self.L100 = np.zeros(self.CA.shape, bool)
        for t in range(I0 - 1, min(I1 + 25, T)):
            v = np.where(self.U[t], a60[t], -np.inf); k = np.argpartition(-v, 100)[:100]; k = k[np.isfinite(v[k])]; self.L100[t, k] = True
        self.trig = {}
        for par in (0, 1):
            half = np.array([s[-1].isdigit() and int(s[-1]) % 2 == par for s in self.sid]); ev = []; last = {}
            for t in range(max(I0, 30), I1):
                c = self.L100[t] & half & (r5[t] <= -0.10) & (r5[t] - m5[t] <= -0.06) & (mx5[t] >= 2 * a20p[t]) & (yoy[t] > 0)
                for j in np.nonzero(c)[0]:
                    if t - last.get(j, -99) < 20: continue
                    last[j] = t; ev.append((t, j))
            self.trig[par] = (ev, half)

    def entry(self, j, e):
        for _ in range(3):
            if e >= self.T - 1: return None
            if self.V[e, j] and self.OA[e, j] > 0 and not self.LU[e, j] and not self.OS[e, j]: return e
            e += 1
        return None

    def trade(self, j, e, A, N):
        e = self.entry(j, e)
        if e is None: return None
        en = self.OA[e, j]; tgt = en * (1 + A) if A else np.inf; k = e; T = self.T
        while k < T - 1:
            if A and k > e and self.OA[k, j] >= tgt: return self._net(en, self.OA[k, j])
            if A and self.V[k, j] and np.isfinite(self.HA[k, j]) and self.HA[k, j] >= tgt and not (k > e and self.LD[k, j]): return self._net(en, tgt)
            r = self.CA[k, j] / en - 1
            if (k - e + 1) >= N or r <= -0.15: break
            k += 1
        x = k + 1
        while x < T - 1 and (self.LD[x, j] or not (self.OA[x, j] > 0 or self.OS[x, j])): x += 1
        return self._net(en, self.OA[x, j] if self.OA[x, j] > 0 else self.CA[x, j])

    @staticmethod
    def _net(en, ex): return ex * (1 - FEE - TAX - SLIP) / (en * (1 + FEE + SLIP)) - 1

    def mfe(self, j, e, N):
        e = self.entry(j, e)
        if e is None: return None
        h = self.HA[e:e + N, j]; c = self.CA[e:e + N, j]; en = self.OA[e, j]
        return np.nanmax(h) / en - 1, np.nanmin(c) / en - 1


def stats(env, ev, A, N):
    rows = [(env.d[t].to_period('M'), r) for (t, j) in ev if (r := env.trade(j, t + 1, A, N)) is not None]
    df = pd.DataFrame(rows, columns=['m', 'r']); mm = df.groupby('m').r.agg(['sum', 'count']); rng = np.random.default_rng(0); bs = []
    for _ in range(NB):
        s = rng.integers(0, len(mm), len(mm)); bs.append(mm['sum'].to_numpy()[s].sum() / mm['count'].to_numpy()[s].sum())
    return dict(n=len(df), mean=df.r.mean(), P=(np.array(bs) > 0).mean(), lt=(df.r <= -0.10).mean(), rt=(df.r >= 0.10).mean())


def main():
    env = Env(); evo, _ = env.trig[1]; eve, halfe = env.trig[0]
    lab = lambda A: '不設' if A is None else f'{A:.0%}'
    L = ['# M-401：策略二停利點——奇數描述與選定、偶數確認\n']
    # 描述：到達率（奇數）
    L.append('## 到達率（奇數 2005–15；進場後 N 日內最高價曾達 +A%）\n| N | ' + ' | '.join(f'+{a:.0%}' for a in AS if a) + ' | MFE 中位數 | MAE 中位數 |\n|' + '---|' * (len(AS) + 2))
    for N in NS:
        mf = [x for (t, j) in evo if (x := env.mfe(j, t + 1, N)) is not None]; M_ = np.array(mf)
        L.append(f'| {N} | ' + ' | '.join(f'{(M_[:, 0] >= a).mean():.0%}' for a in AS if a) + f' | {np.median(M_[:, 0]):+.1%} | {np.median(M_[:, 1]):+.1%} |')
    # 網格（奇數）
    G = {(A, N): stats(env, evo, A, N) for N in NS for A in AS}
    L.append('\n## 出場網格（奇數；平均淨報酬／P／左尾）\n| 停利 \\ 時間停損 | ' + ' | '.join(f'{N} 日' for N in NS) + ' |\n|---|---|---|')
    for A in AS: L.append(f'| {lab(A)} | ' + ' | '.join(f"{G[(A, N)]['mean']:+.2%}／{G[(A, N)]['P']:.2f}／{G[(A, N)]['lt']:.0%}" for N in NS) + ' |')
    order = sorted(G, key=lambda k: -G[k]['mean']); best = order[0]
    if G[order[0]]['mean'] - G[order[1]]['mean'] < 0.002:
        cand = [k for k in order if G[order[0]]['mean'] - G[k]['mean'] < 0.002]
        best = min(cand, key=lambda k: (k[0] if k[0] is not None else 9, k[1]))
    A0, N0 = best
    L.append(f"\n- **選定（事前規則）：停利 {lab(A0)}、時間停損 {N0} 日**（奇數平均 {G[best]['mean']:+.2%}）。")
    # 偶數確認
    S = stats(env, eve, A0, N0)
    base = []
    for t in sorted(set(t for t, _ in eve)):
        rr = [env.trade(j, t + 1, A0, N0) for j in np.nonzero(env.L100[t] & halfe)[0]]; rr = [x for x in rr if x is not None]
        if rr: base.append(np.mean(rr))
    bm = float(np.mean(base))
    seq = [a for a in AS if a is not None]
    nb = [seq[i] for i in (seq.index(A0) - 1, seq.index(A0) + 1) if A0 is not None and 0 <= i < len(seq)] if A0 is not None else [0.20]
    NBR = {a: stats(env, eve, a, N0)['mean'] for a in nb}
    ok = S['mean'] >= 0.005 and S['P'] >= 0.7 and S['mean'] - bm >= 0.005 and S['lt'] <= 0.15 and all(v > 0 for v in NBR.values())
    L.append(f"\n## 偶數確認（只測一次）\n- 選定規則：{S['n']} 筆、平均淨 {S['mean']:+.2%}、P {S['P']:.2f}、左尾 {S['lt']:.1%}、右尾 {S['rt']:.1%}；同日隨機對照 {bm:+.2%}（差 {S['mean'] - bm:+.2%}）。")
    L.append('- 高原（相鄰停利點，同時間停損）：' + '；'.join(f'{lab(a)} {v:+.2%}' for a, v in NBR.items()))
    head = f"偶數確認{'通過' if ok else '失敗'}：停利 {lab(A0)}／{N0} 日，偶數平均淨 {S['mean']:+.2%}（P {S['P']:.2f}，勝隨機 {S['mean'] - bm:+.2%}）"
    L.insert(1, f'**{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])

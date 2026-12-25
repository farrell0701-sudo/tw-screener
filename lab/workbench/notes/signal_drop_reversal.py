# 觀察 O-147（奇數）：訊號股買進後跌下來，能不能反過來當「反轉買點」（使用者假說：停損失敗是因為抱到底會漲回來）
# 事前寫定：
#   訊號（每月取樣、隔日開盤買）：①X1 名單 ②營收池（R4 前 10%）③T_ld 前 10% ④階梯；事件＝買進後 40 日內，收盤首次 ≤ 買價 ×(1−x)，隔日開盤買進；x＝5／10（主）／15／20%；抱 5／10／20（主）／50 日
#   比較：a 絕對淨報酬（扣 0.77%）b 超額（減股池等權）c 減「同一批訊號、同一天、還沒跌到 x 的」＝真正的替代品 d 對照＝沒有任何訊號、同樣跌 x 的股票的 c
#   「可做反轉」標準（x＝10%）：20 日或 50 日的 c ≥ +1.5 點、按年抽樣 95% 不含 0、兩期同號，且左尾（≤−20%，50 日）不高於替代品 3 點
#   前提檢查：觸發後 50 日內收盤回到買價的比例；到原訊號第 50 日仍賠的比例
#   資料：奇數、訊號 2005-01 起、事件的 50 日結果不越過 2024-11-24
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
f_ = Path(__file__).resolve().parent / 'stair_ma60_state.py'; s_ = f_.read_text(encoding='utf-8').replace('Path(__file__)', 'Path(str(f_))'); exec(s_[:s_.index('M60 = ')])
import engine, full
with contextlib.redirect_stdout(io.StringIO()): TL = np.asarray(wb.f('tld').a, float)
X = full.FullSim(engine.load_spec('x_dh5'), B); R4 = np.asarray(B.get('R4M'), float); odd = np.asarray(d.parity) == 1; UA = np.asarray(B.get('U'), bool); O = np.asarray(d.O, float); Cf = pd.DataFrame(C).ffill().to_numpy(); HS = (5, 10, 20, 50); F = {h: wb._fwd(h) for h in HS}; BM = {h: np.array([np.nanmean(F[h][t, um[t]]) if um[t].any() else np.nan for t in range(len(dates))]) for h in HS}
T9 = int(dates.searchsorted(pd.Timestamp('2024-11-24'), side='right')) - 1; rng = np.random.default_rng(9); XR = [t for t in X.rd if dates[t] >= pd.Timestamp('2005-01-01')]; MS = wb._sample_idx('2005-01-01', '2024-08-31', 'M')
def top(A, t, m): j = np.nonzero(m & np.isfinite(A[t]))[0]; return j[A[t, j] >= np.quantile(A[t, j], .9)] if len(j) > 50 else j[:0]
def sig(nm):
    if nm == 'X1 名單': return [(t, X.lists(t)) for t in XR]
    if nm == '營收池': return [(t, top(R4, t, UA[t])) for t in XR]
    if nm == 'T_ld 前 10%': return [(t, top(TL, t, um[t])) for t in MS]
    if nm == '階梯': return [(t, np.nonzero(um[t] & STAIR[t])[0]) for t in MS]
    o = []
    for t in MS: bad = np.zeros(d.N, bool); bad[top(R4, t, UA[t])] = True; bad[top(TL, t, um[t])] = True; bad |= STAIR[t]; j = np.nonzero(um[t] & ~bad)[0]; o.append((t, j))
    return o
def events(nm, x, K=40):
    out = []; seen = set()
    for t, j in sig(nm):
        j = j[odd[j]]; j = j[np.isfinite(O[t + 1, j]) & (O[t + 1, j] > 0)]
        if len(j) < 3 or t + 1 + 50 > T9: continue
        P = Cf[t + 1:min(t + 1 + K, T9 + 1), j] / O[t + 1, j] - 1; hit = P <= -x; k1 = np.where(hit.any(0), hit.argmax(0), 999)
        for q in np.nonzero(k1 < 999)[0]:
            s = t + 1 + k1[q]
            if s + 51 > T9 or (j[q], s) in seen: continue
            seen.add((j[q], s)); alt = j[k1 > k1[q]]; fw = Cf[s + 1:s + 51, j[q]] / O[t + 1, j[q]] - 1; r = dict(t=t, s=s, y=dates[s].year, k=k1[q] + 1, dep=P[k1[q], q], back=(fw >= 0).any(), end=Cf[min(t + 50, T9), j[q]] / O[t + 1, j[q]] - 1, nalt=len(alt))
            for h in HS: v = F[h][s, j[q]]; a = np.nanmean(F[h][s, alt]) if len(alt) else np.nan; r |= {f'r{h}': v - .0077, f'e{h}': v - BM[h][s], f'c{h}': v - a}
            r['al'] = np.nanmean(np.where(np.isfinite(F[50][s, alt]), F[50][s, alt] - .0077 <= -.2, np.nan)) if len(alt) else np.nan; out.append(r)
    return pd.DataFrame(out)
W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(3000)])
def bt(D, c): v = D[[c, 'y']].dropna(); y = v.y.to_numpy() - 2005; x = v[c].to_numpy(); s, n = np.bincount(y, x, 20), np.bincount(y, minlength=20); z = W @ s / np.maximum(W @ n, 1); e = y <= 10; return x.mean() * 100, *np.percentile(z, [2.5, 97.5]) * 100, x[e].mean() * 100, x[~e].mean() * 100
g = lambda b: f'{b[0]:+.1f}（{b[1]:+.1f}～{b[2]:+.1f}；{b[3]:+.1f}／{b[4]:+.1f}）'
NMS = ('X1 名單', '營收池', 'T_ld 前 10%', '階梯', '對照：無訊號'); EV = {}
for x in (.05, .10, .15, .20):
    print(f'\n===== 跌 {x:.0%} 後隔日開盤買 ====='); o = []
    for nm in NMS:
        D = events(nm, x); EV[nm, x] = D; ok = any(bt(D, f'c{h}')[0] >= 1.5 and bt(D, f'c{h}')[1] > 0 and min(bt(D, f'c{h}')[3:]) > 0 for h in (20, 50)) and (D.r50 <= -.2).mean() - D.al.mean() <= .03
        o.append({'訊號': nm, '事件': len(D), '第幾天跌到': int(D.k.median()), '50日內回到成本': f'{D.back.mean():.0%}', '原第50日仍賠': f'{(D.end < 0).mean():.0%}', '淨 5/10/20/50日': '／'.join(f'{D[f"r{h}"].mean() * 100:+.1f}' for h in HS), '50日中位': f'{D.r50.median() * 100:+.1f}', '超額20': g(bt(D, 'e20')), '超額50': g(bt(D, 'e50')), '減同批沒跌 20': g(bt(D, 'c20')), '減同批沒跌 50': g(bt(D, 'c50')), '左尾50 本身/替代': f'{(D.r50 <= -.2).mean():.0%}／{D.al.mean():.0%}', '右尾50': f'{(D.r50 >= .3).mean():.0%}', '過': '✓' if ok else ''})
    print(pd.DataFrame(o).to_string(index=False))
print('\n===== 補充（看過主表後加）：深跌是不是集中在崩跌期；每月等權 =====')
TX = pd.Series(np.asarray(B.get('TAIEX_P'), float)); BEAR = (TX < TX.rolling(200).mean()).to_numpy(); CR = [('2008-01', '2009-03'), ('2011-08', '2011-12'), ('2015-07', '2015-09'), ('2018-10', '2018-12'), ('2020-02', '2020-04'), ('2022-04', '2022-10')]
def mm(D, c): v = D.dropna(subset=[c]).groupby('ym')[c].mean(); y = np.array([p.year for p in v.index]) - 2005; x = v.to_numpy(); s_, n = np.bincount(y, x, 20), np.bincount(y, minlength=20); z = W @ s_ / np.maximum(W @ n, 1); e = y <= 10; return f'{x.mean() * 100:+.1f}（{np.percentile(z, 2.5) * 100:+.1f}～{np.percentile(z, 97.5) * 100:+.1f}；{x[e].mean() * 100:+.1f}／{x[~e].mean() * 100:+.1f}）'
for x in (.10, .15, .20):
    print(f'-- 跌 {x:.0%}')
    for nm in NMS:
        D = EV[nm, x].copy(); D['ym'] = dates[D.s].to_period('M'); n = D.groupby('ym').size().sort_values(ascending=False); inc = np.zeros(len(D), bool)
        for a, b in CR: inc |= ((D.ym >= pd.Period(a)) & (D.ym <= pd.Period(b))).to_numpy()
        E2 = D[~inc]; b_ = BEAR[D.s]; print(f'{nm}：{len(n)} 個月有事件、最多的 10 個月占 {n.iloc[:10].sum() / n.sum():.0%}｜每月等權 超額50 {mm(D, "e50")}、減同批沒跌 20 {mm(D, "c20")}、50 {mm(D, "c50")}｜去崩跌期（剩 {len(E2)}）每月等權 超額50 {mm(E2, "e50")}、減同批 50 {mm(E2, "c50")}｜淨50：大盤線上 {D.r50[~b_].mean() * 100:+.1f}（超額 {D.e50[~b_].mean() * 100:+.1f}、左尾 {(D.r50[~b_] <= -.2).mean():.0%}，{(~b_).sum()} 筆）、線下 {D.r50[b_].mean() * 100:+.1f}（{D.e50[b_].mean() * 100:+.1f}、{(D.r50[b_] <= -.2).mean():.0%}，{b_.sum()} 筆）')
print('\n===== 營收的深跌股 vs 沒訊號的深跌股（同月相減，每月等權）；以及當下是否仍在營收池 =====')
for x in (.10, .15, .20):
    A, Z = EV['營收池', x].copy(), EV['對照：無訊號', x].copy(); 
    for D in (A, Z): D['ym'] = dates[D.s].to_period('M')
    for h in (20, 50): q = (A.groupby('ym')[f'e{h}'].mean() - Z.groupby('ym')[f'e{h}'].mean()).dropna().reset_index(name='v'); print(f'跌 {x:.0%}・{h} 日：營收 − 無訊號 {mm(q, "v")}')
print('\n===== 同一時間直接買 X1 的比較（X1 名單換股日買、抱 50 日、同口徑） =====')
o = []
for t, j in sig('X1 名單'):
    j = j[odd[j]]
    if t + 51 <= T9 and len(j): o += [(t, dates[t].year, F[50][t, q] - .0077, F[50][t, q] - BM[50][t]) for q in j]
V = pd.DataFrame(o, columns=['s', 'y', 'r50', 'e50']).dropna(); V['ym'] = dates[V.s].to_period('M'); print(f'X1：{len(V)} 筆 淨50 {V.r50.mean() * 100:+.1f}、超額50 {g(bt(V, "e50"))}、每月等權 {mm(V, "e50")}、左尾 {(V.r50 <= -.2).mean():.0%}、右尾 {(V.r50 >= .3).mean():.0%}')

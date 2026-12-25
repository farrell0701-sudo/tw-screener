# 觀察 O-153：X1 主候選每月名單依排名切兩半，前半 vs 後半到下次換股的平均獲利差（使用者提問）
# 事前寫定：
#   名單＝x_dh5 lists（不略過）、≥4 檔的月份；奇數檔時正中間那檔不算；換股隔日開盤買 → 下次換股隔日開盤賣、扣來回 1.07%（同 M-494）；隔日漲停鎖死者先剔除再切
#   主排序＝R4M（L-191 取前 10 用的排序；全部代碼已在 L-191、M-459 看過 → 用全部代碼，奇偶並列）；次排序＝離 250 日高、兩因子（R4、離高在 U 內百分位平均，O-081）只看奇數
#   「差距算真的」＝月平均差 95% 不含 0（按月抽樣）、兩期同號、奇偶同號、且勝過隨機切兩半的 95%；四項都要
#   另報：勝率、逐月差距大小、左右尾、流動性與波動、占總獲利比例、名單 >10 檔者
#   資料：2005-01～賣出日 2024-11-24 以前；之後不看
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup
d, B, X, dt, SUR, wb = setup(); U, R4, DH = np.asarray(B.get('U'), bool), np.asarray(B.get('R4M'), float), np.asarray(B.get('DHC250'), float)
AT, AM = np.asarray(wb.f('atrp', n=20).a, float) * 100, pd.DataFrame(np.asarray(d.C, float) * np.asarray(d.V, float)).rolling(20, min_periods=10).mean().to_numpy() if hasattr(d, 'V') else None
odd = np.asarray(d.parity) == 1; T = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')); rows = []
for t, u in zip(X.rd, X.rd[1:]):
    if dt[t] < pd.Timestamp('2005-01-01') or u + 1 >= T: continue
    j = np.asarray(X.lists(t)); e, z = t + 1, u + 1
    if not len(j): continue
    j = j[X.V[e, j] & (X.OA[e, j] > 0) & ~X.LU[e, j] & ~X.OS[e, j]]; ex = lambda s: np.where(X.OA[z, s] > 0, X.OA[z, s], X.Cf[z, s]) / np.where(X.OA[e, s] > 0, X.OA[e, s], np.nan) - 1
    a = np.nonzero(U[t])[0]; pc = lambda M: pd.Series(M[t, a], index=a).rank(pct=True).reindex(j).to_numpy()
    rows.append(pd.DataFrame(dict(t=t, y=dt[t].year, j=j, odd=odd[j], r=ex(j) - .0107, u=np.nanmean(ex(a)), R4=R4[t, j], DH=DH[t, j], two=(pc(R4) + pc(DH)) / 2, atr=AT[t, j], amt=AM[t, j] / 1e8 if AM is not None else np.nan)))
D = pd.concat(rows, ignore_index=True).dropna(subset=['r', 'R4', 'DH']); rg = np.random.default_rng(153)
def halves(D, c):
    D = D.copy(); g = D.groupby('t'); n = g.r.transform('size'); k = g[c].rank(ascending=False, method='first'); D['n'] = n; D['h'] = np.where(k <= n // 2, 1, np.where(k > n - n // 2, 2, 0)); return D[n >= 4]
def gap(H, c='r'): p = H[H.h > 0].pivot_table(index='t', columns='h', values=c, aggfunc='mean'); return p[1], p[2], p[1] - p[2]
def ci(v): v = np.asarray(v, float); z = rg.choice(v, (5000, len(v))).mean(1); return f'{v.mean() * 100:+.2f}（{np.percentile(z, 2.5) * 100:+.2f}～{np.percentile(z, 97.5) * 100:+.2f}）'
yr = lambda s: np.array([dt[i].year for i in s.index])
def rep(nm, H, rnd=True):
    a, b, g = gap(H); y = yr(g); q = f'{nm}：{len(g)} 個月、名單平均 {H.groupby("t").size().mean():.1f} 檔｜前半 {a.mean() * 100:+.2f}%、後半 {b.mean() * 100:+.2f}%、差 {ci(g)} 點｜2005–15 {g[y <= 2015].mean() * 100:+.2f}、2016–24 {g[y > 2015].mean() * 100:+.2f}｜前半贏 {(g > 0).mean():.0%} 的月份、逐月差距標準差 {g.std() * 100:.1f}、中位 {g.median() * 100:+.2f}'
    if rnd:
        Z = []
        K = H[['t', 'r', 'n']].copy()
        for _ in range(1000): K['x'] = rg.random(len(K)); k = K.groupby('t').x.rank(method='first'); K['h'] = np.where(k <= K.n // 2, 1, np.where(k > K.n - K.n // 2, 2, 0)); m = K[K.h > 0].groupby(['t', 'h']).r.mean().unstack(); Z.append((m[1] - m[2]).mean())
        q += f'｜勝過隨機切 {(np.array(Z) < g.mean()).mean():.1%}（隨機 95% 範圍 ±{np.percentile(np.abs(Z), 95) * 100:.2f}）'
    print(q)
def tails(H):
    for h, n in ((1, '前半'), (2, '後半')):
        s = H[H.h == h]; ex = s.r - s.u; print(f'   {n}：{len(s)} 筆、平均 {s.r.mean() * 100:+.2f}%、中位 {s.r.median() * 100:+.2f}%、賺錢 {(s.r > 0).mean():.0%}、≤−10% {(s.r <= -.1).mean():.1%}、≥+20% {(s.r >= .2).mean():.1%}、贏股池 {ex.mean() * 100 + 1.07:+.2f} 點、ATR 中位 {s.atr.median():.2f}%、20 日成交額中位 {s.amt.median():.2f} 億')
H = halves(D, 'R4'); print('一、主排序：R4（全部代碼）'); rep('全部', H); tails(H)
for a, b in ((2005, 2015), (2016, 2024)): print(f' {a}–{b}'); tails(H[H.y.between(a, b)])
tot = H.groupby('t').apply(lambda s: pd.Series({'f': s.r[s.h == 1].sum() / max(len(s), 10), 'b': s.r[s.h == 2].sum() / max(len(s), 10)})); print(f'   依 1／max(n,10) 權重，每月貢獻：前半 {tot.f.mean() * 100:+.2f} 點、後半 {tot.b.mean() * 100:+.2f} 點（前半占 {tot.f.sum() / (tot.f.sum() + tot.b.sum()):.0%}）')
rep('名單 >10 檔', H[H.n > 10]); rep('名單 4～10 檔', H[H.n <= 10]); rep('奇數（名單只取奇數再切）', halves(D[D.odd], 'R4')); rep('偶數', halves(D[~D.odd], 'R4'))
_, _, g = gap(H); c = g.sort_values(); print('   差距最大的 5 個月：', '、'.join(f'{dt[i].date()} {v * 100:+.0f}' for i, v in c.iloc[::-1][:5].items()), '｜最小 5 個月：', '、'.join(f'{dt[i].date()} {v * 100:+.0f}' for i, v in c[:5].items())); print(f'   去掉前後各 5 個月 {c[5:-5].mean() * 100:+.2f}'); print('   逐年差', '、'.join(f'{y} {v * 100:+.1f}' for y, v in g.groupby(yr(g)).mean().items()))
D['q'] = np.nan; n = D.groupby('t').r.transform('size'); k = D.groupby('t').R4.rank(ascending=False, method='first'); D['q'] = np.where(n >= 8, np.ceil(k / n * 4), np.nan); m = D.dropna(subset=['q']).groupby(['t', 'q']).r.mean().unstack(); print('   名單 ≥8 檔切四份（1＝R4 最強）每月平均 %：', (m.mean() * 100).round(2).to_dict(), '｜2005–15', (m[yr(m) <= 2015].mean() * 100).round(2).to_dict(), '｜2016–24', (m[yr(m) > 2015].mean() * 100).round(2).to_dict())
print('\n二、次排序（只看奇數）')
for c, nm in (('DH', '離高點近 → 遠'), ('two', '兩因子綜合')): h = halves(D[D.odd], c); rep(nm, h); tails(h)

# ── 使用者更正（2026-12-26）：「月換股時的報酬，前半與後半」；兩種讀法都算（描述，無判準；同名單、全部代碼、≥4 檔的月份）
#   三、依當月實際報酬排序：賺最多的一半 vs 最少的一半（事後排序，只描述離散程度，不能事前知道）
#   四、同一次持有依時間切：隔日開盤 → 中點開盤 → 下次隔日開盤（天數為奇數時中間那天歸後半）；不扣成本；另報減股池、前半漲多者後半是否續強
print('\n三、依當月報酬排序（事後；扣來回 1.07%）'); H3 = halves(D, 'r'); rep('全部', H3, False); a, b, g = gap(H3); y = yr(g)
for lo, hi in ((2005, 2015), (2016, 2024)): k = (y >= lo) & (y <= hi); print(f'   {lo}–{hi}：前半 {a[k].mean() * 100:+.2f}%、後半 {b[k].mean() * 100:+.2f}%、差 {g[k].mean() * 100:.2f}')
print(f'   前半也賠錢的月份 {(a < 0).mean():.0%}、後半也賺錢的月份 {(b > 0).mean():.0%}；差距 10～90 百分位 {np.percentile(g, 10) * 100:.1f}～{np.percentile(g, 90) * 100:.1f}'); m = H3.assign(q=np.where(H3.n >= 8, np.ceil(H3.groupby('t').r.rank(ascending=False, method='first') / H3.n * 4), np.nan)).dropna(subset=['q']).groupby(['t', 'q']).r.mean().unstack(); print('   切四份（1＝最賺）每月平均 %：', (m.mean() * 100).round(2).to_dict())
al = H3.groupby('t').r.mean(); up = al > 0; print(f'   名單平均賺錢的月份（{up.mean():.0%}）：前半 {a[up].mean() * 100:+.2f}、後半 {b[up].mean() * 100:+.2f}；賠錢的月份：前半 {a[~up].mean() * 100:+.2f}、後半 {b[~up].mean() * 100:+.2f}')
print('\n四、同一次持有的前半段 vs 後半段（不扣成本）'); nx = dict(zip(X.rd[:-1], X.rd[1:])); o = []; px = lambda i, s: np.where(X.OA[i, s] > 0, X.OA[i, s], X.Cf[i, s])
for t, s in H.groupby('t'): e, z = t + 1, nx[t] + 1; c = e + (z - e) // 2; j = s.j.to_numpy(); a = np.nonzero(U[t] & (X.OA[e] > 0))[0]; o.append(pd.DataFrame(dict(t=t, y=dt[t].year, j=j, r1=px(c, j) / px(e, j) - 1, r2=px(z, j) / px(c, j) - 1, u1=np.nanmean(px(c, a) / px(e, a) - 1), u2=np.nanmean(px(z, a) / px(c, a) - 1), n1=c - e, n2=z - c)))
Q = pd.concat(o, ignore_index=True); M = Q.groupby('t')[['r1', 'r2', 'u1', 'u2', 'n1', 'n2', 'y']].mean(); print(f'   天數 前半 {M.n1.mean():.1f}、後半 {M.n2.mean():.1f}')
for nm, p, q in (('X1 名單', M.r1, M.r2), ('可交易股池', M.u1, M.u2), ('X1 − 股池', M.r1 - M.u1, M.r2 - M.u2)): v = q - p; k = M.y <= 2015; print(f'   {nm}：前半 {ci(p)}、後半 {ci(q)}、後半 − 前半 {ci(v)}｜2005–15 前 {p[k].mean() * 100:+.2f} 後 {q[k].mean() * 100:+.2f}、2016–24 前 {p[~k].mean() * 100:+.2f} 後 {q[~k].mean() * 100:+.2f}｜後半較好的月份 {(v > 0).mean():.0%}')
Q['hi'] = Q.groupby('t').r1.rank(ascending=False, method='first') <= Q.groupby('t').r1.transform('size') / 2; v = Q[Q.hi].groupby('t').r2.mean() - Q[~Q.hi].groupby('t').r2.mean(); y = yr(v); print(f'   前半段漲多的一半 − 漲少的一半，後半段報酬差 {ci(v)}｜2005–15 {v[y <= 2015].mean() * 100:+.2f}、2016–24 {v[y > 2015].mean() * 100:+.2f}；兩半後段各 {Q[Q.hi].groupby("t").r2.mean().mean() * 100:+.2f}、{Q[~Q.hi].groupby("t").r2.mean().mean() * 100:+.2f}')

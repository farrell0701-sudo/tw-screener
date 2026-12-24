# 觀察 O-142（奇數）：大盤空頭時，階梯股的品質（使用者提出）
# 事前寫定：
#   空頭（主）＝訊號日加權指數收盤 < 200 日均線（隔日開盤才買，無前視）；對照定義＝多空點之下（L-155）、離 250 日高跌逾 20%
#   品質三面：①結果（50 日淨、比股池、比報酬指數、左右尾、勝率）②數量（每月檔數、占股池比例）③體質（beta、波動、離高、營收年增、營收創高、年增驚喜）
#   關鍵對照＝同日、波動相近的階梯外股票（同日 ATR 最接近的 5 檔平均）：扣掉「只是低波動」之後還剩多少
#   「空頭仍有品質」標準：空頭時階梯 − 同波動對照 > 0、按年抽樣 95% 不含 0、兩期同號、去掉 2008 仍為正
#   另列（後見之明，只描述）：之後 50 日大盤續跌／反彈時的表現
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
f_ = Path(__file__).resolve().parent / 'stair_ma60_state.py'; s_ = f_.read_text(encoding='utf-8').replace('Path(__file__)', 'Path(str(f_))'); exec(s_[:s_.index('M60 = ')])                       # 沿用 O-141 的階梯、股池
F50 = wb._fwd(50); BM = np.array([np.nanmean(F50[t, um[t]]) if um[t].any() else np.nan for t in range(len(dates))]); tr = np.asarray(d.taiex_tr, float); MF = wb._fwd_mkt(50)
px = pd.Series(np.asarray(B.get('TAIEX_P'), float)); b200 = (px < px.rolling(200).mean()).to_numpy(); bl = np.asarray(B.get('BEAR_BULLLINE'), bool) if False else None
sys.path.insert(0, str(LAB / 'exp')); from L155 import bull_line
bl = bull_line(px.to_numpy(), dates); dd = (px / px.rolling(250).max() - 1).to_numpy(); BR = {'200 日線下（主）': b200, '多空點之下': bl, '離高跌逾 20%': dd <= -.2}
with contextlib.redirect_stdout(io.StringIO()): DH = np.asarray(wb.f('dist_high', n=250).a); Y3 = np.asarray(wb.f('rev_yoy', m=3).a); RH = np.asarray(wb.f('rev_high').a); SU = np.asarray(wb.f('rev_surprise').a); R60 = np.asarray(wb.f('ret', n=60).a)
lr = pd.DataFrame(pd.DataFrame(C).ffill().to_numpy()).pct_change().to_numpy(); mr = np.r_[0, tr[1:] / tr[:-1] - 1]; r_ = pd.DataFrame(np.clip(lr, -.11, .11)); mm = pd.Series(mr); cov = r_.mul(mm, axis=0).rolling(120, min_periods=100).mean() - r_.rolling(120, min_periods=100).mean().mul(mm.rolling(120, min_periods=100).mean(), axis=0); BETA = cov.div(mm.rolling(120, min_periods=100).var(ddof=0), axis=0).to_numpy()
rows = []; cntm = []
for t in wb._sample_idx('2005-01-01', '2024-08-31', 'M'):
    j = np.nonzero(um[t] & np.isfinite(F50[t]) & np.isfinite(SP[t]) & np.isfinite(AP[t]))[0]; s = STAIR[t, j]; a, o = j[s], j[~s]; cntm.append((t, len(a), len(j)))
    if not len(a) or len(o) < 10: continue
    nb = np.abs(np.log(AP[t, o])[None] - np.log(AP[t, a])[:, None]).argpartition(5, 1)[:, :5]; g = o[nb]; rows.append(pd.DataFrame({'t': t, 'j': a, 'cell': SI[t, a] * 10 + AI[t, a], 'r': F50[t, a] - .0077, 'cr': F50[t, g].mean(1) - .0077, 'cl': (F50[t, g] - .0077 <= -.2).mean(1), 'e': F50[t, a] - BM[t], 'm': F50[t, a] - MF[t], 'v': F50[t, a] - F50[t, g].mean(1), 'pool': BM[t], 'mk': MF[t], 'atr': AP[t, a], 'catr': AP[t, g].mean(1), 'beta': BETA[t, a], 'cbeta': np.nanmean(BETA[t, g], 1), 'dh': DH[t, a], 'y3': Y3[t, a], 'cy3': np.nanmedian(Y3[t, g], 1), 'rh': np.where(np.isfinite(RH[t, a]), RH[t, a] > 0, np.nan), 'crh': np.nanmean(np.where(np.isfinite(RH[t, g]), RH[t, g] > 0, np.nan), 1), 'su': SU[t, a], 'r60': R60[t, a]}))
D = pd.concat(rows, ignore_index=True); D['yr'] = dates[D.t].year; M = pd.DataFrame(cntm, columns=['t', 'n', 'pool']); M['yr'] = dates[M.t].year
rng = np.random.default_rng(6); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(3000)])
def bt(D, c, a, b=None):
    y, v = D.yr.to_numpy() - 2005, D[c].to_numpy(float); f = lambda m: (np.bincount(y[m], v[m], 20), np.bincount(y[m], minlength=20)); s, n = f(a); p = s.sum() / n.sum(); z = W @ s / np.maximum(W @ n, 1)
    if b is not None: s, n = f(b); p -= s.sum() / n.sum(); z = z - W @ s / np.maximum(W @ n, 1)
    return f'{p * 100:+.1f}（{np.percentile(z, 2.5) * 100:+.1f}～{np.percentile(z, 97.5) * 100:+.1f}）'
E_ = (D.yr <= 2015).to_numpy(); pc = lambda v: f'{v * 100:+.1f}'
def row(n, k): v = D[k]; q = lambda c: f'{D[c][k & E_].mean() * 100:+.1f}／{D[c][k & ~E_].mean() * 100:+.1f}'; return dict(組=n, 筆數=len(v), 月數=v.t.nunique(), 淨=pc(v.r.mean()), 中位=pc(v.r.median()), 勝率=f'{(v.r > 0).mean():.0%}', 股池淨=pc(v.groupby('t').pool.first().mean() - .0077), 比股池=bt(D, 'e', k), 比報酬指數=bt(D, 'm', k), 比同波動=bt(D, 'v', k), 同波動兩期=q('v'), 左尾=f'{(v.r <= -.2).mean():.1%}', 同波動左尾=f'{v.cl.mean():.1%}', 右尾=f'{(v.r >= .3).mean():.1%}')
def body(n, k): v = D[k]; return {'組': n, 'beta 階梯/對照': f'{v.beta.median():.2f}／{v.cbeta.median():.2f}', 'ATR%': f'{v.atr.median():.2f}／{v.catr.median():.2f}', '離52週高': pc(v.dh.median()), '前60日漲幅': pc(v.r60.median()), '近3月營收年增 階梯/對照': f'{pc(v.y3.median())}／{pc(v.cy3.median())}', '營收創高占比 階梯/對照': f'{v.rh.mean():.0%}／{v.crh.mean():.0%}', '年增驚喜z': round(v.su.median(), 2)}
tb = lambda R: print(pd.DataFrame(R).to_string(index=False))
print('一、結果（奇數、每月取樣、50 日、扣 0.77%）'); R = [];
for n, z in BR.items(): k = z[D.t.to_numpy()]; R += [row(n, k), row(n[:5] + '—以外', ~k)]
tb(R); k0 = b200[D.t.to_numpy()]; print('空頭 − 多頭：比股池', bt(D, 'e', k0, ~k0), '；比同波動', bt(D, 'v', k0, ~k0), '；去掉 2008 的空頭：'); tb([row('200 日線下・去 2008', k0 & (D.yr != 2008).to_numpy()), row('200 日線下・只有 2008', k0 & (D.yr == 2008).to_numpy())])
print('\n二、數量'); 
for n, z in BR.items(): q = z[M.t]; print(f'{n}：空頭 {q.sum()} 個月、平均 {M.n[q].mean():.0f} 檔（中位 {M.n[q].median():.0f}）、占股池 {(M.n / M.pool)[q].mean():.1%}、不到 5 檔的月份 {(M.n[q] < 5).sum()}；其他 {(~q).sum()} 個月、{M.n[~q].mean():.0f} 檔、{(M.n / M.pool)[~q].mean():.1%}')
print('\n三、體質（訊號日，中位數）'); tb([body('空頭（200 日線下）', k0), body('多頭', ~k0)])
print('\n四、各格（空頭 200 日線下）'); tb([dict(格=n, **{k: v for k, v in row('', k0 & (D.cell == a * 10 + b).to_numpy()).items() if k in ('筆數', '淨', '比股池', '比同波動', '左尾')}) for (a, b), n in CL.items() if (k0 & (D.cell == a * 10 + b).to_numpy()).sum() > 0])
print('\n五、之後 50 日大盤怎麼走（後見之明，只描述；空頭 200 日線下）'); mk = D.mk.to_numpy(); tb([dict(大盤平均=pc(D[k0 & z].groupby('t').mk.first().mean()), **row(n, k0 & z)) for n, z in (('續跌 >5%', mk <= -.05), ('−5～+5%', (mk > -.05) & (mk < .05)), ('反彈 >5%', mk >= .05))])
print('\n六、空頭走多久（跌破 200 日線後第幾個交易日）'); s = pd.Series(b200); age = s.groupby((~s).cumsum()).cumsum().to_numpy()[D.t.to_numpy()]; tb([row(n, k0 & z) for n, z in (('1～20 日', age <= 20), ('21～60 日', (age > 20) & (age <= 60)), ('>60 日', age > 60))])
print('\n七、逐段空頭（200 日線下、月取樣連續段）'); q = b200[M.t]; seg = (np.diff(np.r_[0, q.astype(int)]) == 1).cumsum() * q; sm = dict(zip(M.t, seg)); D['seg'] = D.t.map(sm); tb([dict(段=f'{dates[M.t[seg == i].min()]:%Y-%m}～{dates[M.t[seg == i].max()]:%Y-%m}', 月數=int((seg == i).sum()), 檔數=len(v), 階梯淨=pc(v.r.mean()), 股池淨=pc(v.groupby('t').pool.first().mean() - .0077), 大盤=pc(v.groupby('t').mk.first().mean()), 比股池=pc(v.e.mean()), 比同波動=pc(v.v.mean()), 左尾=f'{(v.r <= -.2).mean():.0%}') for i in range(1, seg.max() + 1) if len(v := D[D.seg == i])])
# 補充（口徑檢查，看過主表後加）：每月等權（同月先平均），避免檔數多的月份主導；0 檔月份另列
print('\n八、每月等權（先算同月平均再平均各月）'); G = D.groupby('t').agg(r=('r', 'mean'), e=('e', 'mean'), m=('m', 'mean'), v=('v', 'mean'), pool=('pool', 'first'), mk=('mk', 'first'), n=('r', 'size'), lt=('r', lambda x: (x <= -.2).mean())).reset_index(); G['yr'] = dates[G.t].year
for n, z in BR.items():
    for nm, k in ((n, z[G.t]), (n + '・去 2008', z[G.t] & (G.yr != 2008).to_numpy()), (n + '・≥5 檔', z[G.t] & (G.n >= 5).to_numpy()), (n + '—以外', ~z[G.t])):
        k = np.asarray(k); e0 = (G.yr <= 2015).to_numpy(); print(f"{nm}：{k.sum()} 個月、階梯淨 {pc(G.r[k].mean())}、股池淨 {pc(G['pool'][k].mean() - .0077)}、比股池 {bt(G, 'e', k)}、比同波動 {bt(G, 'v', k)}（兩期 {pc(G.v[k & e0].mean())}／{pc(G.v[k & ~e0].mean())}）、階梯虧損月 {(G.r[k] < 0).mean():.0%} vs 股池 {(G['pool'][k] < .0077).mean():.0%}、最差月 {pc(G.r[k].min())} vs {pc(G['pool'][k].min())}")
for n, z in BR.items(): q = z[M.t] & (M.n == 0).to_numpy(); P = pd.Series(BM)[M.t[q]].dropna(); print(f'{n}：0 檔的月份 {q.sum()} 個，股池之後 50 日 {pc(P.mean())}（{(P > 0).mean():.0%} 為正）')

# 觀察 O-220 第三段（看過第二段之後的診斷，不改判定）：W3（有股票期貨）為什麼失敗——檔數太少，還是這些股票本來就不弱？
#   ①W3 有做的那些月份，從 W2（成交額前 1/3 的 SP 反面）每月隨機抽同樣檔數 500 次，看 W3 落在哪裡：在 5～95% 內＝分不出來、只是檔數少
#   ②同樣月份 W2 全部買齊的結果；③放寬日量門檻（≥10 口、有交易就算）的檔數與結果
#   ④獨立核對：名單用工作台函式另算一次、每日帳連乘對回第一段的開盤報酬
#   ⑤融券這條路：成交額前 1/3 的 SP 反面，名單日當天有沒有融券餘額限額（可融券）、換股成本估算
from pathlib import Path
SRC_ = Path(__file__).with_name('weak_stocks_short_b.py').read_text(encoding='utf-8'); b0_ = SRC_.index("RP = np.asarray(wb.f('price_raw')"); b1_ = SRC_.index('OA_, C_ ='); b2_ = SRC_.index("print('\\n⑤ 每日帳')"); exec(SRC_[:b0_]); ts = sorted(Q.t.unique()); exec(SRC_[b1_:b2_]); rng = np.random.default_rng(2202)
fd_ = lambda t: FV.iloc[FV.index.searchsorted(dt[t], side='right') - 1]; Q['fv'] = np.concatenate([fd_(t).reindex(sid[q.j]).to_numpy(float) if dt[t] >= FV.index[0] else np.full(len(q), np.nan) for t, q in Q.groupby('t', sort=False)])
def A_(m, mn=3, c=.0015): cost[id(m)] = np.zeros(T); r, on, n1, n2 = book(m, mn); e = cost[id(m)]; ok = on & xs.notna().to_numpy(); return r, on, e, n1, n2, ok
W3, W2 = Q.G3 & Q.fut, Q.G3 & (Q.am > 2 / 3); r3, on3, e3, n1, n2, ok3 = A_(W3); mon = [t for t in ts if (W3 & (Q.t == t)).sum() >= 3]; inm = Q.t.isin(mon); net = lambda r, e, ok: sh((mkd - r - e * 2 * .0017)[ok]); netB = lambda r, e, ok: sh(((xs.to_numpy() + .5 * (-r - e * .003)) / 1.2)[ok])
r2, on2, e2, m1, m2, ok2 = A_(W2 & inm); g = lambda m: FM(bs2(Q[m].groupby('t').m20.mean())); print(f'W3 {len(mon)} 個月、每月 {n1:.1f} 檔：A 淨夏普 {net(r3, e3, ok3):.2f}、B 夏普 {netB(r3, e3, ok3):.2f}、20 日減大盤 {g(W3 & inm)}\n同月份 W2 全部（每月 {m1:.0f} 檔）：A {net(r2, e2, ok2):.2f}、B {netB(r2, e2, ok2):.2f}、20 日減大盤 {g(W2 & inm)}；B 放現金 {sh((xs.to_numpy() / 1.2)[ok3]):.2f}')
cnt = {t: int((W3 & (Q.t == t)).sum()) for t in mon}; pool_ = {t: Q.index[W2 & (Q.t == t)].to_numpy() for t in mon}; Z = []
for _ in range(300):
    m = pd.Series(False, index=Q.index); m.loc[np.concatenate([rng.choice(pool_[t], min(cnt[t], len(pool_[t])), replace=False) for t in mon])] = True; r, on, e, *_x, ok = A_(m); Z.append((net(r, e, ok), netB(r, e, ok)))
Z = np.array(Z); print(f'① 從 W2 隨機抽同樣檔數：A 夏普 中位 {np.median(Z[:, 0]):.2f}（5～95% {np.percentile(Z[:, 0], 5):.2f}～{np.percentile(Z[:, 0], 95):.2f}），W3 在第 {(Z[:, 0] < net(r3, e3, ok3)).mean():.0%}；B 夏普 中位 {np.median(Z[:, 1]):.2f}（{np.percentile(Z[:, 1], 5):.2f}～{np.percentile(Z[:, 1], 95):.2f}），W3 在第 {(Z[:, 1] < netB(r3, e3, ok3)).mean():.0%}')
print('③ 日量門檻'); 
for nm, m in (('≥50 口', Q.G3 & (Q.fv >= 50)), ('≥10 口', Q.G3 & (Q.fv >= 10)), ('有掛牌', Q.G3 & (Q.fv >= 0)), ('SP 反面＋離高遠 ≥10 口', Q.G4 & (Q.fv >= 10)), ('SP 反面＋離高遠 有掛牌', Q.G4 & (Q.fv >= 0))):
    r, on, e, a, b, ok = A_(m); print(f'  {nm}：每月 {a:.0f} 檔、{b} 月｜A 淨夏普 {net(r, e, ok):.2f}｜B 夏普 {netB(r, e, ok):.2f} vs 放現金 {sh((xs.to_numpy() / 1.2)[ok]):.2f}、空台指期 {sh(((xs.to_numpy() + .5 * (-mkd - e * .0004)) / 1.2)[ok]):.2f}｜20 日減大盤 {g(m)}、減股池 {FM(bs2(Q[m].groupby("t").e20.mean()))}')
m = Q.fv >= 0; print(f'  對照：有股票期貨的全部股票 20 日減大盤 {g(m)}；其中 SP 反面 − 其他 {FM(bs2((Q[m & Q.G3].groupby("t").r20.mean() - Q[m & ~Q.G3].groupby("t").r20.mean()).dropna()))}')
bad = 0; k = 0; A1 = wb.f('rev_surprise').a
for t in (ts[40], ts[150]): q = Q[Q.t == t]; v = A1[t + 2, q.j]; r_ = pd.Series(v).rank(pct=True).to_numpy(); print(f'④ {str(dt[t])[:10]} 工作台另算的驚喜排名：SP 反面 {np.isfinite(r_[q.G3]).sum()} 檔中最低 1/3 占 {(r_[q.G3] <= .345).mean():.0%}')
rW, onW, *_ = A_(W2); 
for a, b in zip(ts[60:63], ts[61:64]): j = Q.j[(Q.t == a) & W2]; x = np.nanmean(OA_[b + 1, j] / OA_[a + 1, j]) - 1; print(f'   {str(dt[a])[:10]} 下一期開盤對開盤 {x * 100:+.2f}%；每日帳（含首尾合併）{(np.prod(1 + rW[a + 2:b + 1]) - 1) * 100:+.2f}%（少首尾兩段）')
import glob; f0 = sorted(glob.glob(TT_ + 'TaiwanStockMarginPurchaseShortSale/*.parquet')); print(f0[:2], len(f0)); h = pd.read_parquet(f0[len(f0) // 2]); print(h.columns.tolist())

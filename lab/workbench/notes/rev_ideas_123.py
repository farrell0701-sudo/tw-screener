# O-148（①連續性與加速度、②已被定價）、O-149（③同族群溢出）；奇數、每月換股日、可交易池
# 事前標準：
#   ① 連續 ≥2 個月超預期 − 單月大超：到下次換股或 50 日 ≥ +1.0 點、按年抽樣 95% 不含 0、兩期同號；「加速」同標準
#   ② 超預期股中，公告前漲多（前 1/3）− 漲少（後 1/3）：若「已被定價」成立應 ≤ −1.0 點、95% 不含 0、兩期同號
#   ③ 控制自己的驚喜、公布期漲幅、動能後，同族群驚喜（或同族群公布期漲幅）每 1 標準差 ≥ +0.2 點／期、95% 不含 0、兩期同號
from pathlib import Path
exec((Path(__file__).resolve().parent / 'rev_ideas_panel.py').read_text(encoding='utf-8').split("if __name__ ==")[0])
hi = A.p0 >= .8; h1, h2, h3 = A.p1 >= .8, A.p2 >= .8, A.p3 >= .8; ALL = np.ones(len(A), bool)
acc = (A.y1 > A.y1a) & (A.y1a > A.y1b); acc3 = A.y3 > A.y3a + .05; X1c = (A.dh >= -.05) & (A.wr < 20)
def tab(gr):
    o = []
    for n, k in gr: b, c = one(k, 'e_m'), one(k, 'e_r50'); o.append({'組': n, '每期檔數': round(k.groupby(A.t).sum().mean(), 1), '到換股超額': fm(b), '50日超額': fm(c), '50日左尾/右尾': f'{(A.r50[k] <= -.2).mean():.0%}／{(A.r50[k] >= .3).mean():.0%}', '下月仍超預期': f'{(A.np1[k] >= .8).mean():.0%}', '下月驚喜分位': round(A.np1[k].mean() * 100)})
    print(pd.DataFrame(o).to_string(index=False))
print('===== ① 連續性（超預期＝年增驚喜在當日可交易池前 20%）====='); G1 = [('沒有超預期', ~hi), ('全部超預期', hi), ('單月（前兩月都沒有）', hi & ~h1 & ~h2), ('連續 2 個月', hi & h1 & ~h2), ('連續 3 個月以上', hi & h1 & h2), ('連續 4 個月以上', hi & h1 & h2 & h3), ('單月、且幅度最大（前 5%）', (A.p0 >= .95) & ~h1 & ~h2)]; tab(G1)
S1_, C2 = hi & ~h1 & ~h2, hi & h1; print('連續 ≥2 − 單月：到換股', fm(dif(C2, S1_, 'e_m')), '；50 日', fm(dif(C2, S1_, 'e_r50'))); print('連續 ≥3 − 單月：到換股', fm(dif(hi & h1 & h2, S1_, 'e_m')), '；50 日', fm(dif(hi & h1 & h2, S1_, 'e_r50')))
Q = A.assign(b=pd.qcut(A.p0, [0, .8, .85, .9, .95, 1], labels=False, duplicates='drop')); z = []                                                                                           # 同驚喜強度內比較
for b in (1, 2, 3, 4): k = (Q.b == b); z.append((gm(k & C2, 'e_r50') - gm(k & S1_, 'e_r50')).dropna())
z = pd.concat(z).groupby(level=0).mean(); print('同樣驚喜強度內，連續 ≥2 − 單月（50 日）', fm(bs(z, dt[z.index].year)))
print('\n加速（單月年增連 2 個月往上）；加速3（近 3 月年增比 3 個月前高 5 點以上）'); tab([('超預期・加速', hi & acc), ('超預期・沒加速', hi & ~acc), ('連續≥2・加速', C2 & acc), ('連續≥2・沒加速', C2 & ~acc), ('超預期・加速3', hi & acc3), ('超預期・沒加速3', hi & ~acc3)])
for n, a, b in (('超預期：加速 − 沒加速', hi & acc, hi & ~acc), ('連續≥2：加速 − 沒加速', C2 & acc, C2 & ~acc), ('超預期：加速3 − 沒加速3', hi & acc3, hi & ~acc3), ('原文組合（連續≥2 且加速）− 單月大超', C2 & acc, S1_)): print(f'{n}：到換股 {fm(dif(a, b, "e_m"))}；50 日 {fm(dif(a, b, "e_r50"))}')
print('\n放進 X1 名單內'); print('X1：連續≥2 − 單月 到換股', fm(dif(A.x1 & C2, A.x1 & S1_, 'e_m')), '；50 日', fm(dif(A.x1 & C2, A.x1 & S1_, 'e_r50')), '｜X1 全部 50 日', fm(one(A.x1, 'e_r50')), '到換股', fm(one(A.x1, 'e_m')))
print('\n===== ② 公告前已漲多 vs 漲少 =====')
for nm, base in (('超預期（前 20%）', hi), ('營收池（R4 前 10%）', A.pool), ('X1 名單', A.x1)):
    for c, l in (('pre20', '公布前 20 日'), ('pre60', '公布前 60 日'), ('ann', '公布期 1 日→換股日')):
        s = A[base].groupby('t')[c].rank(pct=True).reindex(A.index); a, b = s > 2 / 3, s <= 1 / 3; r = dif(a, b, 'e_r50'); print(f'{nm}・{l} 漲多 − 漲少：到換股 {fm(dif(a, b, "e_m"))}；50 日 {fm(r)}；左尾 {(A.r50[a] <= -.2).mean():.0%} vs {(A.r50[b] <= -.2).mean():.0%}')
s = A[hi].groupby('t').pre60.rank(pct=True).reindex(A.index); f = A[hi].groupby('t').ann.rank(pct=True).reindex(A.index); print('超預期內 公布前60日 × 公布期 50 日超額：', '；'.join(f'{x}{y} {fm(one(a & b, "e_r50"))}' for x, a in (('前漲多・', s > .5), ('前漲少・', s <= .5)) for y, b in (('公布期漲多', f > .5), ('公布期漲少', f <= .5))))
print('\n===== ③ 同族群溢出 ====='); print('同族群驚喜 vs 自己驚喜 相關', round(A.groupby('t')[['p0', 'ps_s']].corr(method='spearman').iloc[0::2, 1].mean(), 2), '；有族群資料', f'{A.ps_s.notna().mean():.0%}')
def fmb(cols, y, k=ALL):
    o = {}
    for t, v in A[k].dropna(subset=cols + [y]).groupby('t'):
        if len(v) < 60: continue
        Z = v[cols].rank(pct=True); Z = (Z - Z.mean()) / Z.std(); o[t] = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z], v[y], rcond=None)[0][1:]
    o = pd.DataFrame(o, index=cols).T; return {c: bs(o[c], dt[o.index].year) for c in cols}
for lv, l in (('s', '細族群'), ('i', '大產業')):
    for y, yn in (('e_m', '到換股'), ('e_r50', '50 日')):
        print(f'{l}・{yn} 每 1 標準差：單獨 同族驚喜 {fm(fmb([f"ps_{lv}"], y)[f"ps_{lv}"], n=2)}；同族公布期漲幅 {fm(fmb([f"pa_{lv}"], y)[f"pa_{lv}"], n=2)}'); r = fmb([f'ps_{lv}', f'pa_{lv}', f'pm_{lv}', 'p0', 'ann', 'ret120', 'ret20', 'atr'], y); print('   控制後：', '；'.join(f'{c} {fm(r[k], n=2)}' for k, c in ((f'ps_{lv}', '同族驚喜'), (f'pa_{lv}', '同族公布期漲幅'), (f'pm_{lv}', '同族60日動能'), ('p0', '自己驚喜'), ('ann', '自己公布期漲幅'))))
ps = A.groupby('t').ps_s.rank(pct=True); own = A.groupby('t').ann.rank(pct=True); print('族群強、自己還沒漲（同族驚喜前 20% ∩ 自己公布期漲幅後 50%）50 日', fm(one((ps >= .8) & (own <= .5), 'e_r50')), '；族群弱、自己也沒漲', fm(one((ps <= .2) & (own <= .5), 'e_r50'))); print('X1 名單內 同族驚喜上半 − 下半', fm(dif(A.x1 & (A[A.x1].groupby('t').ps_s.rank(pct=True).reindex(A.index) > .5), A.x1 & (A[A.x1].groupby('t').ps_s.rank(pct=True).reindex(A.index) <= .5), 'e_m')), '（到換股）', fm(dif(A.x1 & (A[A.x1].groupby('t').ps_s.rank(pct=True).reindex(A.index) > .5), A.x1 & (A[A.x1].groupby('t').ps_s.rank(pct=True).reindex(A.index) <= .5), 'e_r50')), '（50 日）')

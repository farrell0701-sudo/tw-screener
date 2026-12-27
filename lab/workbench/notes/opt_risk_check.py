"""看過 opt_risk_overheat 後才加：①通過者是否撐得過換門檻、換過熱定義 ②把訊號整段隨機錯位 1,000 次（保留訊號與大盤各自的連續性），5 個訊號取最大倍數，看實際倍數有多罕見（含多重比較）
③10 段過熱急跌逐段：訊號有沒有亮、誤報幾段 ④只在『過熱且溢價高』時減半、維持 20 日，對照固定曝險與錯位訊號。"""
import io, contextlib
s = open('opt_risk_overheat.py', encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()): exec(s.split("al = pd.Series(True")[0])
exec('def pf' + s.split('def pf')[1].split('\nR_ =')[0]); al = pd.Series(True, index=px.index); K5 = ['ATM', '偏斜', '溢價', 'PCO', 'dIV5']
def rt(sig, ev, base, th=80): k = base & sig.notna() & ev.notna() & y0; h = sig[k] >= th; e = ev[k].astype(float); return e[h].mean() / e[~h].mean() if h.any() and e[~h].mean() > 0 else np.nan
hs = {'主(3%,前30%)': hot, '離高≤2%': (px / px.rolling(250).max() >= .98) & ((px / px.shift(60) - 1).rolling(750, min_periods=500).rank(pct=True) >= .7), '離高≤5%': (px / px.rolling(250).max() >= .95) & ((px / px.shift(60) - 1).rolling(750, min_periods=500).rank(pct=True) >= .7), '前20%': (px / px.rolling(250).max() >= .97) & ((px / px.shift(60) - 1).rolling(750, min_periods=500).rank(pct=True) >= .8), '高於200日線10%': px / px.rolling(200).mean() >= 1.10, '廣度': hot2}
print('①溢價：過熱定義 × 急跌門檻（倍數；門檻 80）'); print(pd.DataFrame({n: {f'≤−{int(x*100)}%': rt(PC.溢價, (mn <= -x).where(mn.notna()), h) for x in (.05, .06, .07, .08, .10)} for n, h in hs.items()}).T.round(2).to_string())
print('  訊號門檻 70/80/90：', [round(rt(PC.溢價, A, hot, q), 2) for q in (70, 80, 90)], '；dIV5 全部日 B', [round(rt(PC.dIV5, B, al, q), 2) for q in (70, 80, 90)], '；ATM 全部日 A', [round(rt(PC.ATM, A, al, q), 2) for q in (70, 80, 90)])
print('\n②錯位檢驗（250～T−250 日隨機位移 1,000 次）'); L = len(px); sh = rng.integers(250, L - 250, 1000); i0 = int((PC.ATM.notna() & y0).to_numpy().argmax())
for nm, ev, b in (('A 過熱急跌', A, hot), ('B 一起跌', B, al), ('A 全部日急跌', A, al)):
    act = {c: rt(PC[c], ev, b) for c in K5}; V = PC[K5].iloc[i0:]; M = []
    for q in sh: W = pd.DataFrame(np.roll(V.to_numpy(), int(q) % len(V), 0), index=V.index, columns=K5); M.append([rt(W[c].reindex(px.index), ev, b) for c in K5])
    M = np.array(M); mx = np.nanmax(M, 1); print(nm, {c: f'{act[c]:.2f} 單項p={np.nanmean(M[:, i] >= act[c]):.2f} 五選一p={np.mean(mx >= act[c]):.2f}' for i, c in enumerate(K5)})
print('\n③過熱急跌逐段（段＝過熱且之後 20 日最低 ≤−7% 的連續日，間隔 >20 日算新段）'); t = np.nonzero((A.fillna(0).astype(bool) & hot & y0).to_numpy())[0]; g = np.split(t, np.nonzero(np.diff(t) > 20)[0] + 1)
for q in g: ii = px.index[q]; print(f'  {ii[0].date()}～{ii[-1].date()}（{len(q)} 日）最低 {mn[ii].min()*100:.0f}%：' + '  '.join(f'{c} {int((PC[c][ii] >= 80).sum())}/{len(q)}' for c in K5 + ['RV20']))
for c in ('溢價', 'ATM', 'dIV5'):
    z = np.nonzero((hot & (PC[c] >= 80) & y0 & A.notna()).to_numpy())[0]; u = np.split(z, np.nonzero(np.diff(z) > 20)[0] + 1); hit = sum(bool(A.iloc[q].astype(bool).any()) for q in u); print(f'  {c}：過熱且訊號高 共 {len(u)} 段，之後真的急跌 {hit} 段，誤報 {len(u)-hit} 段（{(len(u)-hit)/len(u):.0%}）')
print('\n④減半維持 20 日'); R_ = G.組合; lab = {'過熱＋溢價高': hot & (PC.溢價 >= 80), '過熱＋ATM高': hot & (PC.ATM >= 80), '過熱（不看選擇權）': hot, 'dIV5高': PC.dIV5 >= 80}
def ov(sg):
    e = 1 - .5 * sg.astype(float).rolling(20, min_periods=1).max().shift(2).reindex(R_.index).fillna(0); r = R_ * e - e.diff().abs().fillna(0) * .0045; f = e.mean(); return pf(r.to_numpy()), pf((R_ * f).to_numpy()), f, r
for n, x in lab.items():
    a, b, f, r = ov(x); D0 = a[2] - b[2]; P_ = []
    for q in sh[:300]: xx = pd.Series(np.roll(x.iloc[i0:].to_numpy(), int(q) % (len(x) - i0)), index=x.index[i0:]).reindex(px.index).fillna(False).astype(bool); u, v, *_ = ov(xx); P_.append(u[2] - v[2])
    sg = [(pf(r[m].to_numpy())[2], pf((R_ * f)[m].to_numpy())[2]) for m in (R_.index.year <= 2015, R_.index.year > 2015)]; print(f'{n}：曝險 {f:.0%} 訊號 年化{a[0]:.1f} 回撤{a[1]:.1f} Calmar {a[2]:.2f}｜固定 {b[0]:.1f}/{b[1]:.1f}/{b[2]:.2f}｜兩期 訊號|固定 {[f"{p:.2f}|{q:.2f}" for p, q in sg]}｜錯位訊號勝率 {np.mean(np.array(P_) >= D0):.0%}')

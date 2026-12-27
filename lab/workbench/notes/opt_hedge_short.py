"""觀察（接 O-193；使用者同意）：股票不動，只在「過熱＋波動率溢價高」時放空台指期，能不能保護 X1 50＋SP 50
【執行前覆盤，寫於看結果之前】
反駁先寫：L-189B 避險方向因保護力不足結案；本訊號更少出現、10 段過熱急跌只抓到 6 段；13 段組合回撤起點只亮 2 段 → 很可能補不到最深回撤（−22.6% 在 2021-04～05、2008）。
訊號（O-193 原樣，不調）：主＝過熱 ∩ 溢價百分位 ≥80；次＝過熱 ∩ ATM ≥80；對照＝只看過熱、IV 5 日變化 ≥80。
執行：t 日收盤訊號 → t＋1 開盤放空，最後一次訊號後維持 20 個交易日 → 隔日開盤回補。TX 連續合約（M-463 continuous，結算前一日收盤換月）。
比例：0.5 倍淨值（主；約等於組合對大盤的敏感度 0.63 再保守）、1.0 倍（次）。成本每邊 0.05%（同 L-189），換月算兩邊。損益每日併入（組合日報酬＋比例×空單日報酬）。未計保證金占用。
期間 2007-01～2024-11-22；樣本內；大盤 2024-11-25 起不看；X1＋SP 全部代碼（已用過）。
判準（事前固定；主訊號 × 0.5 倍）：①全期 Calmar ≥ +0.15 ②最大回撤淺 ≥2 點 ③2007–15、2016–24 的 Calmar 差皆 ≥ −0.05 ④ΔCalmar 贏過 ≥95% 的隨機錯位訊號（1,000 次；同樣天數與連續性）。四項全過才算有用。
另報：空單本身的損益、每段明細、和固定比例空單（同平均曝險）比較、13 段回撤期間空單補了多少。
事前預期：不過（80%）；空單平均成本接近 0，但回撤改善 <2 點。"""
import io, contextlib
s = open('opt_risk_overheat.py', encoding='utf-8').read()
with contextlib.redirect_stdout(io.StringIO()): exec(s.split("al = pd.Series(True")[0])
exec('def pf' + s.split('def pf')[1].split('\nR_ =')[0]); import M463
f, ex_, _, _ = M463.load(); H = M463.continuous(f, ex_); H = H[H.index <= END]; R_ = G.組合; ix = R_.index; H = H.reindex(ix); print('期貨缺值日', int(H.c.isna().sum()), '；日報酬與指數相關', round((H.c / H.cprev - 1).corr(px.pct_change().reindex(ix)), 3))
full_, op_, on_ = (H.c / H.cprev - 1).fillna(0).to_numpy(), (H.o / H.cprev - 1).fillna(0).to_numpy(), (H.c / H.o - 1).fillna(0).to_numpy(); roll = H.roll_close.fillna(False).to_numpy(bool); C_ = .0005
def short(sig):    # sig：全期布林（index=px.index）→ 1 倍空單日報酬、持有布林
    w = sig.astype(float).rolling(20, min_periods=1).max().shift(1).reindex(ix).fillna(0).to_numpy() > 0    # w[t]＝t 日開盤後持有
    p = np.r_[False, w[:-1]]; r = np.where(w & p, -full_, np.where(w & ~p, -on_, np.where(~w & p, -op_, 0.))) - C_ * (w != p) - 2 * C_ * (w & roll); return r, w
SIG = {'主 過熱＋溢價': hot & (PC.溢價 >= 80), '次 過熱＋ATM': hot & (PC.ATM >= 80), '只看過熱': hot, 'IV5日變化': PC.dIV5 >= 80}; SIG = {k: v.fillna(False).astype(bool) for k, v in SIG.items()}
b0 = R_.to_numpy(); p1, p2 = ix.year <= 2015, ix.year > 2015; f3 = lambda r: tuple(round(float(q), 2) for q in pf(r)); B0 = pf(b0); print('組合', f3(b0), '兩期', f3(b0[p1]), f3(b0[p2])); L0 = int((PC.溢價.notna() & (px.index >= ix[0])).to_numpy().argmax()); sh = np.random.default_rng(5).integers(250, len(px) - L0 - 250, 1000)
for n, sg in SIG.items():
    r, w = short(sg); en = int((w & ~np.r_[False, w[:-1]]).sum()); act = r[w | np.r_[False, w[:-1]]]; print(f'\n## {n}：放空 {w.mean():.0%} 時間、{en} 段；1 倍空單累計 {(np.prod(1+r)-1)*100:+.1f}%、年化 {(np.prod(1+r)**(252/len(r))-1)*100:+.2f}%（2007–15 {(np.prod(1+r[p1])-1)*100:+.0f}%、2016–24 {(np.prod(1+r[p2])-1)*100:+.0f}%）')
    for k in (.5, 1.):
        q = b0 + k * r; z = pf(q); fx = b0 - k * w.mean() * full_; d1, d2 = pf(q[p1])[2] - pf(b0[p1])[2], pf(q[p2])[2] - pf(b0[p2])[2]; P_ = []
        for u in sh if (n.startswith('主') or n.startswith('次')) else sh[:200]: v = pd.Series(np.roll(sg.iloc[L0:].to_numpy(), int(u)), index=sg.index[L0:]).reindex(px.index).fillna(False).astype(bool); P_.append(pf(b0 + k * short(v)[0])[2] - B0[2])
        pw = np.mean(z[2] - B0[2] > np.array(P_)); ok = z[2] - B0[2] >= .15 and z[1] - B0[1] >= 2 and min(d1, d2) >= -.05 and pw >= .95
        print(f' {k} 倍：年化/回撤/Calmar {f3(q)} Δ {z[2]-B0[2]:+.2f}、回撤淺 {z[1]-B0[1]:+.1f} 點、兩期Δ {d1:+.2f}/{d2:+.2f}、贏過錯位 {pw:.0%}（錯位中位 {np.median(P_):+.2f}）｜固定空單同平均 {f3(fx)}｜{"過" if ok else "不過"}')
r, w = short(SIG['主 過熱＋溢價']); print('\n主訊號逐段（1 倍空單；組合同期）'); st = np.nonzero(w & ~np.r_[False, w[:-1]])[0]; T_ = []
for a in st: e = a + int(np.argmin(np.r_[w[a:], False])); e = min(e, len(w) - 1); T_.append((ix[a].date(), ix[e].date(), e - a, (np.prod(1 + r[a:e + 1]) - 1) * 100, (np.prod(1 + b0[a:e + 1]) - 1) * 100))
T_ = pd.DataFrame(T_, columns=['進', '出', '日', '空單%', '組合%']); print(T_.round(1).to_string()); print('賺的段', int((T_['空單%'] > 0).sum()), '／', len(T_), '平均賺', round(T_['空單%'][T_['空單%'] > 0].mean(), 1), '平均賠', round(T_['空單%'][T_['空單%'] <= 0].mean(), 1), '最好一段拿掉後累計', round((np.prod(1 + T_['空單%'].sort_values()[:-1] / 100) - 1) * 100, 1))
nv0 = np.cumprod(1 + b0); wd = nv0 / np.maximum.accumulate(np.r_[1, nv0])[1:] - 1; i = 0; print('\n組合 ≥10% 回撤段：0.5 倍空單補了多少'); tot = []
while i < len(wd):
    if wd[i] > -1e-12: i += 1; continue
    z = i
    while z < len(wd) and wd[z] < -1e-12: z += 1
    if wd[i:z].min() <= -.10: e = i + int(np.argmin(wd[i:z])); g = (np.prod(1 + .5 * r[i:e + 1]) - 1) * 100; tot.append(g); print(f'  {ix[i-1].date()}→{ix[e].date()} 組合 {wd[e]*100:.1f}%：空單補 {g:+.1f} 點（持有 {w[i:e+1].mean():.0%} 天）')
    i = z
print('有補到（>1 點）', sum(g > 1 for g in tot), '／', len(tot))

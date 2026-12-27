"""觀察（奇數、每月第一個交易日、2005-01～2024-08）：QT 穩勢區扣掉「同一天、動能相近」的股票後還剩多少
【執行前覆盤，寫於看結果之前】
問題：QT＝價差（動能）＋低波動兩條件。低波動在動能之外有沒有額外貢獻？
舊紀錄：O-073 是跨日期合併的格子拆解；O-074 只控制市值／成交額／產業 → 同日動能配對沒做過。
定義：QT 同 O-067（價差≥10% 且 ATR<2.5%，或價差 30～50% 且 ATR 2.5～4.26%）。
配對：同一天、同奇數股池、非 QT；最近 5 檔。
  主口徑 A：價差相差 ≤ max(2 點, 價差的 10%)
  穩健 B：A ＋ 120 日漲幅相差 ≤ max(5 點, 漲幅絕對值的 20%)
  反向 C：ATR% 相差 ≤ 0.15 點、價差 <10%（看動能那一半的貢獻）
不控制 ATR、也不控制 T_ld（T_ld≈價差÷ATR，等於把低波動也扣掉）。
報酬：wb._fwd(50) 隔日開盤進、50 日後開盤出。左尾＝扣 0.77% 後 ≤−20%；右尾 ≥+30%。
統計：先算每天平均差，再跨日平均（當天配到 ≥3 檔才算）；區間＝年區塊抽樣 2000 次。
判準（事前固定，主口徑 A）：
  「還在」＝差 >0 且 95% 下界 >0，且 2005–15、2016–24 皆 >0；「消失」＝區間含 0；左尾另外判。
事前預期：平均縮到 +1～+1.5 點，左尾明顯較薄。
已知限制：QT 定義看過奇數圖後才定（奇數非盲）；對照組波動一定較高；固定切點帶時期效應。保留集不看、偶數不看。"""
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = pd.DataFrame(d.C); um = wb._mask(wb.universe(min_amt_q=0.2))
e12 = C.ewm(span=12, adjust=False).mean().to_numpy(); e200 = C.ewm(span=200, adjust=False).mean().to_numpy()
cnt = C.expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, float) * 100
R120 = (C.ffill() / C.ffill().shift(120) - 1).to_numpy() * 100
QT = ((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26))
F = wb._fwd(50) * 100.; MK = wb._fwd_mkt(50) * 100
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); par = d.parity == 1
rows = {k: [] for k in 'ABC'}; base = []; bal = {k: [] for k in 'ABC'}
for t in idx:
    pool = um[t] & par & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(F[t]) & np.isfinite(R120[t])
    q = np.nonzero(pool & QT[t])[0]; o = np.nonzero(pool & ~QT[t])[0]; pm = F[t, pool].mean()
    pl = ((F[t, pool] - .77) <= -20).mean()
    for j in q: base.append((t, j, F[t, j], MK[t], pm, pl))
    for j in q:
        ds = np.abs(SP[t, o] - SP[t, j]); okA = ds <= max(2, .1 * SP[t, j]); dr = np.abs(R120[t, o] - R120[t, j])
        okB = okA & (dr <= max(5, .2 * abs(R120[t, j]))); da = np.abs(AP[t, o] - AP[t, j]); okC = (da <= .15) & (SP[t, o] < 10)
        for k, ok, key in (('A', okA, ds), ('B', okB, ds / max(2, .1 * SP[t, j]) + dr / max(5, .2 * abs(R120[t, j]))), ('C', okC, da)):
            c = np.nonzero(ok)[0]
            if len(c) == 0: continue
            m = o[c[np.argsort(key[c], kind='stable')[:5]]]; x = F[t, m]
            rows[k].append((t, j, F[t, j], x.mean(), (F[t, j] - .77 <= -20), ((x - .77) <= -20).mean(), F[t, j] >= 30, (x >= 30).mean(), F[t, j] > .77, (x > .77).mean(), len(m), SP[t, j], SP[t, m].mean(), AP[t, j], AP[t, m].mean(), R120[t, j], R120[t, m].mean(), np.median(x)))
col = 't j q c qL cL qR cR qW cW n spq spc apq apc rq rc cmed'.split()
rng = np.random.default_rng(1)
def boot(s, w=None):   # s: 每日差（index=日期）
    y = s.index.year; ys = np.unique(y); g = {a: s[y == a].to_numpy() for a in ys}
    b = [np.concatenate([g[a] for a in rng.choice(ys, len(ys))]).mean() for _ in range(2000)]
    return s.mean(), *np.quantile(b, [.025, .975])
fm = lambda z: f'{z[0]:+.2f}（{z[1]:+.2f}～{z[2]:+.2f}）'
B = pd.DataFrame(base, columns='t j q mk pm pl'.split()); B['date'] = d.dates[B.t]
print('QT 全部', len(B), '筆；月份', B.t.nunique(), '／', len(idx))
res = {}
for k in 'ABC':
    D = pd.DataFrame(rows[k], columns=col).astype({'qL': float, 'qR': float, 'qW': float}); D['date'] = d.dates[D.t]; res[k] = D
    D = D.merge(B[['t', 'j', 'mk', 'pm']], on=['t', 'j'])
    g = D.groupby('date'); n = g.size(); keep = n[n >= 3].index; m = g.mean(numeric_only=True).loc[keep]
    print(f'\n== {k}：配到 {len(D)}／{len(B)}（{len(D)/len(B):.0%}）；可用月份 {len(keep)}；平均對照 {D.n.mean():.1f} 檔')
    print(f'平衡 QT｜對照：價差 {D.spq.mean():.1f}｜{D.spc.mean():.1f}  ATR {D.apq.mean():.2f}｜{D.apc.mean():.2f}  120日漲幅 {D.rq.mean():.1f}｜{D.rc.mean():.1f}')
    print(f'分層（同一批、逐日平均）：原始 {m.q.mean():+.2f}；減大盤 {(m.q-m.mk).mean():+.2f}；減股池 {(m.q-m.pm).mean():+.2f}；減配對 {(m.q-m.c).mean():+.2f}')
    for nm, a, b in (('平均', 'q', 'c'), ('左尾', 'qL', 'cL'), ('右尾', 'qR', 'cR'), ('勝率', 'qW', 'cW')):
        f = 1 if nm == '平均' else 100; s = (m[a] - m[b]) * f
        p = [boot(s[s.index < '2016']), boot(s[s.index >= '2016'])]
        print(nm, f'QT {m[a].mean()*f:.2f} 對照 {m[b].mean()*f:.2f} 差 {fm(boot(s))} ｜2005–15 {fm(p[0])}｜2016–24 {fm(p[1])}')
    s = m.q - m.c; print('逐日差 中位', f'{s.median():+.2f}', '為正月份', f'{(s>0).mean():.0%}', '；合併每筆', f'{(D.q-D.c).mean():+.2f}', '；每筆差中位', f'{(D.q-D.c).median():+.2f}')
    y = s.groupby(s.index.year).mean(); print('分年', ' '.join(f'{a}:{v:+.1f}' for a, v in y.items()))
    if k == 'A':
        D['段'] = pd.cut(D.spq, [10, 15, 20, 30, 50, 999], right=False)
        for b, x in D.groupby('段', observed=True): print('價差', b, len(x), f'平均差 {(x.q-x.c).mean():+.2f} 左尾 {x.qL.mean():.1%} vs {x.cL.mean():.1%} 右尾 {x.qR.mean():.1%} vs {x.cR.mean():.1%} ATR {x.apq.mean():.2f}|{x.apc.mean():.2f}')
        D['mkq'] = D.mk; mm = m.copy(); mm['s'] = s; mm['g'] = np.where(mm.mk <= -5, '大盤後50日≤-5', np.where(mm.mk >= 5, '≥+5', '中間'))
        print(mm.groupby('g').agg(月=('s', 'size'), 差=('s', 'mean'), QT左尾=('qL', 'mean'), 對照左尾=('cL', 'mean')).round(3))
        print('單筆標準差 QT', round(D.q.std(), 1)); D.to_pickle('/tmp/A.pkl')

# M-473：距 250 日高 5%～15% ＋ 勻速上漲（無驚喜），收盤進、持有 60 日。判準見 registry_M.md M-473。
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import wb
from M403 import nw

END = pd.Timestamp('2024-11-24'); H = 60; COST = 0.0077
C_EV, C_CT, C_RD, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#6b6b6b'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'Noto Sans CJK JP', 'DejaVu Sans'], 'axes.unicode_minus': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 10, 'axes.titlecolor': INK, 'font.size': 9})


def main():
    with contextlib.redirect_stdout(io.StringIO()): wb.init()
    d = wb._d(); T, N = d.T, d.N; U = wb.universe(min_amt_q=0.2, parity='all'); um = wb._mask(U)
    steady = np.asarray(((wb.f('trend_r2', n=20).shift(1) >= 0.8) & (wb.f('up_days', n=10).shift(1) >= 6)
                         & (wb.f('pullback', n=20, k=10).shift(1) >= -0.06)).a, bool)
    sur = np.asarray(((wb.f('ret_z', n=20) >= 2.5) & (wb.f('vol_ratio', short=1, long=20) >= 2)).a, bool)
    dh = np.asarray(wb.f('dist_high', n=250).a, np.float64); band = (dh >= -0.15) & (dh < -0.05)
    r1 = np.asarray(wb.f('ret', n=1).a, np.float64)
    lim = np.where(d.dates < pd.Timestamp('2015-06-01'), 0.065, 0.095)[:, None]
    buy = um & np.isfinite(d.C) & ~(r1 >= lim)
    t0 = int(d.dates.searchsorted(pd.Timestamp('2005-01-01'))); tE = int(d.dates.searchsorted(END, side='right')) - 1 - (H + 1)
    live = np.zeros(T, bool); live[t0:tE + 1] = True; buy &= live[:, None]
    X = np.full((T, N), np.nan); X[:-(H + 1)] = d.Ofill[H + 1:]
    net = np.clip(X / d.C - 1, -0.9, 3.0) - COST
    rmean = np.nanmean(np.where(buy & np.isfinite(net), net, np.nan), axis=1)
    ctl = buy & band & ~steady
    cmean = np.nanmean(np.where(ctl & np.isfinite(net), net, np.nan), axis=1)
    sig = buy & band & steady & ~sur
    # 冷卻 20 日
    ev = []; last = np.full(N, -10 ** 9)
    for t in range(T):
        js = np.nonzero(sig[t])[0]
        for j in js[t - last[js] > 20]:
            if np.isfinite(net[t, j]): ev.append((t, j)); last[j] = t
    ev = np.array(ev); t_, j_ = ev[:, 0], ev[:, 1]
    E = pd.DataFrame({'t': t_, 'j': j_, '日期': d.dates[t_], '偶': d.parity[j_] == 0, 'net': net[t_, j_], 'vsR': net[t_, j_] - rmean[t_], 'vsC': net[t_, j_] - cmean[t_]})
    E['ma200'] = np.asarray(wb.f('mkt_above_ma', n=200).a, bool)[t_]
    L = [f'# M-473：距高 5%～15% ＋ 勻速上漲，收盤進、持有 {H} 日（2005～2024-11-24）\n']
    # 控制組左尾（同落點非勻速，股日合併）
    def ctl_lt(par, a, b):
        tm = (d.dates >= a) & (d.dates <= b); m = ctl & tm[:, None] & (d.parity[None, :] == par); v = net[m]; v = v[np.isfinite(v)]
        return np.mean(v <= -0.2), np.mean(v), np.median(v)
    sets = {'確認：偶數 2005～2024-11': (0, '2005-01-01', '2024-11-24'), '偶數 2005–15': (0, '2005-01-01', '2015-12-31'), '偶數 2016–24': (0, '2016-01-01', '2024-11-24'),
            '參考：奇數 2005～2024-11（看過）': (1, '2005-01-01', '2024-11-24')}
    L += ['| 資料集 | 筆數 | 60 日淨 | 中位數 | 勝率 | 左尾 ≤ −20% | 同落點非勻速：淨／中位／左尾 | − 非勻速（月）| NW t | − 隨機 |', '|---|---|---|---|---|---|---|---|---|---|']
    R = {}
    for sn, (par, a, b) in sets.items():
        S = E[(E['偶'] == (par == 0)) & (E['日期'] >= a) & (E['日期'] <= b)]
        m = S.groupby(S['日期'].dt.to_period('M'))['vsC'].mean(); mm, tt = nw(m)
        lt = (S.net <= -0.2).mean(); clt, cm, cmed = ctl_lt(par, a, b)
        R[sn] = dict(d=mm, t=tt, lt=lt, clt=clt, vr=S.vsR.mean(), n=len(S))
        L.append(f'| {sn} | {len(S):,} | {S.net.mean():+.2%} | {S.net.median():+.2%} | {(S.net > 0).mean():.0%} | {lt:.1%} | {cm:+.2%}／{cmed:+.2%}／{clt:.1%} | {mm:+.2%} | {tt:.1f} | {S.vsR.mean():+.2%} |')
    a, b1, b2 = R['確認：偶數 2005～2024-11'], R['偶數 2005–15'], R['偶數 2016–24']
    c1 = a['d'] >= 0.01 and a['t'] >= 2.0 and b1['d'] > 0 and b2['d'] > 0; c2 = a['lt'] - a['clt'] <= 0.01; c3 = a['vr'] >= 0.015
    ok = c1 and c2 and c3
    L += ['', f'- ①勻速 − 同落點非勻速 ≥ +1.0%、t ≥ 2、兩段 > 0：{"✓" if c1 else "✗"}（{a["d"]:+.2%}，t {a["t"]:.1f}；兩段 {b1["d"]:+.2%}／{b2["d"]:+.2%}）',
          f'- ②左尾不高於非勻速 1pt 以上：{"✓" if c2 else "✗"}（{a["lt"]:.1%} vs {a["clt"]:.1%}）', f'- ③比同日隨機 ≥ +1.5%：{"✓" if c3 else "✗"}（{a["vr"]:+.2%}）',
          f'\n**確認{"通過 → 可登記 L-198" if ok else "不通過 → 本方向結案（剩餘預算不用）"}**']
    # 大盤狀態（全部代碼，描述）
    L += ['\n## 大盤 200 日線（全部代碼，描述）', '| 狀態 | 筆數 | 60 日淨 | − 非勻速 | − 隨機 |', '|---|---|---|---|---|']
    for lab, S in (('線上', E[E.ma200]), ('線下', E[~E.ma200])): L.append(f'| {lab} | {len(S):,} | {S.net.mean():+.2%} | {S.vsC.mean():+.2%} | {S.vsR.mean():+.2%} |')
    # 與 X1 主候選的月相關
    try:
        from data import Base; import engine, full
        B = Base(); xs = full.FullSim(engine.load_spec('x_dh5'), B); xr = xs.path(0, 1000, end=str(END.date()))[0]
        xm = (1 + xr).groupby(xr.index.to_period('M')).prod() - 1
        em = E.groupby(E['日期'].dt.to_period('M'))['net'].mean()
        j = pd.concat([em, xm], axis=1, keys=['e', 'x']).dropna()
        L.append(f'\n與 X1 主候選（x_dh5）月報酬相關（事件依進場月平均 60 日淨報酬 vs x_dh5 當月報酬，{len(j)} 個月）：{j.e.corr(j.x):+.2f}（注意：60 日報酬跨三個月，只是粗估）')
    except Exception as ex: L.append(f'\n（X1 相關未算：{ex}）')
    # ── 落點（全部代碼，描述）──
    bbp = np.asarray(wb.f('bb_pos').a)[t_, j_]; run = np.asarray(wb.f('dist_low', n=250).a)[t_, j_]; dhv = dh[t_, j_]
    ma50 = np.asarray(wb.f('ma_dist', n=50).a)[t_, j_]
    Cff = d.Cff; since = np.array([249 - int(np.nanargmax(Cff[max(0, t - 249):t + 1, j])) if t >= 249 else np.nan for t, j in zip(t_, j_)])
    E['dh'], E['bb'], E['run'], E['since'], E['ma50'] = dhv, bbp, run, since, ma50
    E['ex'] = E.vsR
    def tab(col, bins, labs, name):
        out = ['', f'| {name} | 筆數 | 60 日超額（− 隨機） | 中位數 | 左尾 ≤ −20% | 右尾 ≥ +30% |', '|---|---|---|---|---|---|']
        g = pd.cut(E[col], bins, labels=labs)
        for lab in labs:
            S = E[g == lab]
            if len(S): out.append(f'| {lab} | {len(S):,} | {S.ex.mean():+.2%} | {S.ex.median():+.2%} | {(S.net <= -0.2).mean():.1%} | {(S.net >= 0.3).mean():.1%} |')
        return out
    L += ['\n## 訊號落點（全部代碼 2005～2024-11，描述；之後據以改規則只能用前瞻保留集驗證）']
    L += tab('dh', [-0.151, -0.11, -0.08, -0.05], ['距高 11%～15%', '距高 8%～11%', '距高 5%～8%'], '距 250 日高')
    L += tab('since', [-1, 20, 60, 120, 260], ['≤ 20 日', '21～60 日', '61～120 日', '> 120 日'], '距上次 250 日高點')
    L += tab('run', [-0.01, 0.3, 0.6, 1.0, 99], ['< 30%', '30%～60%', '60%～100%', '> 100%'], '距 250 日低點漲幅')
    L += tab('bb', [-9, 0.5, 0.8, 9], ['< 0.5', '0.5～0.8', '> 0.8'], '布林位置（1＝上軌）')
    L += tab('ma50', [-9, 0.05, 0.10, 9], ['< 5%', '5%～10%', '> 10%'], '高於 50 日線')
    # ── 圖 ──
    out = LAB / 'results' / 'M473'; out.mkdir(parents=True, exist_ok=True)
    K = np.arange(-60, 61); path = np.full((len(E), len(K)), np.nan); ok_t = (t_ >= 60) & (t_ + 60 < T)
    tv, jv = t_[ok_t], j_[ok_t]
    for ki, k in enumerate(K):
        Rk = np.full((T, N), np.nan)
        if k >= 0: Rk[:T - k] = Cff[k:] / Cff[:T - k]
        else: Rk[-k:] = Cff[:T + k] / Cff[-k:]
        mk = np.nanmean(np.where(um & np.isfinite(Rk), Rk, np.nan), axis=1)
        path[ok_t, ki] = Rk[tv, jv] - mk[tv]
    pm, pq1, pq3 = np.nanmean(path, 0) * 100, np.nanpercentile(path, 25, 0) * 100, np.nanpercentile(path, 75, 0) * 100
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.6))
    a0 = ax[0, 0]; a0.fill_between(K, pq1, pq3, color=C_EV, alpha=.15, lw=0, label='25～75 百分位'); a0.plot(K, pm, color=C_EV, lw=2, label='平均')
    a0.axvline(0, color=INK2, lw=.8, ls='--'); a0.axhline(0, color='#cccccc', lw=.8)
    a0.set_title('訊號前後的累積超額（相對同日股池，%）'); a0.set_xlabel('距訊號日（交易日）'); a0.legend(fontsize=8, frameon=False)
    a0.annotate(f'前 60 日 {pm[0]:+.1f}%', (-60, pm[0]), xytext=(-58, pm[0] + 2), fontsize=8, color=INK2)
    a0.annotate(f'後 60 日 {pm[-1]:+.1f}%', (60, pm[-1]), xytext=(25, pm[-1] + 2), fontsize=8, color=INK2)
    for axx, col, xl, rng in ((ax[0, 1], 'dh', '距 250 日高（%）', (-15, -5)), (ax[0, 2], 'since', '距上次 250 日高點（交易日）', (0, 250))):
        v = E[col].dropna() * (100 if col == 'dh' else 1); axx.hist(v, bins=30, range=rng, color=C_EV, alpha=.85, rwidth=.92)
        axx.set_title(f'落點分布：{xl}'); axx.set_xlabel(xl); axx.set_ylabel('筆數')
    a3 = ax[1, 0]; v = E['run'].dropna() * 100; a3.hist(v.clip(upper=200), bins=40, color=C_EV, alpha=.85, rwidth=.92)
    a3.set_title('落點分布：距 250 日低點漲幅（%，200 以上歸入 200）'); a3.set_xlabel('%'); a3.set_ylabel('筆數')
    a4 = ax[1, 1]; y = E.groupby(E['日期'].dt.year).agg(ex=('ex', 'mean'), n=('ex', 'size'))
    a4.bar(y.index, y.ex * 100, color=C_EV, width=.7); a4.axhline(0, color=INK2, lw=.8)
    a4.set_title('逐年 60 日超額（− 同日隨機，%）'); a4.set_xlabel('進場年')
    for yr, row in y.iterrows():
        if row.ex < 0: a4.text(yr, row.ex * 100 - 0.6, f'{row.ex * 100:.1f}', ha='center', fontsize=7, color=INK2)
    a5 = ax[1, 2]; ev_ = E[~E['偶']].net if False else E.net
    cn = net[ctl & np.isfinite(net)]; rng_ = (-60, 100); bins = np.linspace(*rng_, 61)
    a5.hist(np.clip(cn * 100, *rng_), bins=bins, density=True, color=C_CT, alpha=.45, label='同落點非勻速')
    a5.hist(np.clip(ev_ * 100, *rng_), bins=bins, density=True, color=C_EV, alpha=.55, label='勻速（訊號）')
    a5.axvline(0, color=INK2, lw=.8); a5.set_title('60 日淨報酬分布（%）'); a5.legend(fontsize=8, frameon=False)
    fig.suptitle('M-473 勻速靠近高點：訊號落點（全部代碼 2005～2024-11；描述）', fontsize=11, color=INK); fig.tight_layout()
    fig.savefig(out / '圖1_落點.png', dpi=110); plt.close(fig)
    # 圖 2：落點分組的 60 日超額
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for axx, col, bins, labs, ttl in ((ax[0], 'dh', [-0.151, -0.11, -0.08, -0.05], ['11～15%', '8～11%', '5～8%'], '距 250 日高'),
                                      (ax[1], 'since', [-1, 20, 60, 120, 260], ['≤20', '21～60', '61～120', '>120'], '距上次高點（日）'),
                                      (ax[2], 'run', [-0.01, 0.3, 0.6, 1.0, 99], ['<30%', '30～60%', '60～100%', '>100%'], '距 250 日低點漲幅')):
        g = pd.cut(E[col], bins, labels=labs); s = E.groupby(g, observed=False).agg(m=('ex', 'mean'), med=('ex', 'median'))
        x = np.arange(len(labs)); axx.bar(x - 0.18, s.m * 100, width=.34, color=C_EV, label='平均')
        axx.bar(x + 0.18, s.med * 100, width=.34, color=C_RD, label='中位數'); axx.axhline(0, color=INK2, lw=.8)
        axx.set_xticks(x, labs); axx.set_title(f'{ttl}：60 日超額（%）'); axx.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(out / '圖2_落點分組.png', dpi=110); plt.close(fig)
    L.append('\n圖：`圖1_落點.png`（前後路徑、落點分布、逐年、報酬分布）、`圖2_落點分組.png`。')
    head = f'勻速靠近高點：確認{"通過" if ok else "不通過"}（偶數 − 非勻速 {a["d"]:+.2%}，t {a["t"]:.1f}；− 隨機 {a["vr"]:+.2%}）'
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])

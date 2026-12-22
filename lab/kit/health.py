# X1 主候選每月檢查（模擬交易程式每次執行時自動計算；只監控，不改交易）：
#   1. 策略健康檢查（M-483）：帳本口徑全期回測（2005 起、不略過候選、不錯開）的 12 個月／6 個月超額，月底判定。
#   2. 營收更正檢查（M-485）：每個換股日，用「當時的營收」與「現在的營收」各算一次名單，看差幾檔。
#      當時的營收取自 tw-data 的 git 歷史（下一個交易日 09:00 前最後一次提交）。
# 門檻與判準寫在 lab/registry/registry_M.md，這裡只照抄，不可在這裡改。
import io, subprocess, sys
import numpy as np, pandas as pd

T12, T6, NCON, COOL = -0.036, -0.069, 3, 6             # M-483
FIRST = pd.Timestamp('2026-12-01'); NEED, WAIT, OKR = 6, 60, 0.95   # M-485
REV = 'derived/month_revenue.parquet'
NOWIN = 0x08000000 if sys.platform.startswith('win') else 0


def _roll(ex, n):
    c = np.concatenate([[0.0], np.cumsum(np.log1p(ex))]); out = np.full(len(ex), np.nan); out[n - 1:] = np.expm1(c[n:] - c[:-n]); return out


def excess(sim, B):
    """滾動 12／6 個月超額（日報酬差連乘，同 M-483）。"""
    s = sim.path(0, skip=0.0, offset=False)[0]
    tr = pd.Series(np.asarray(B.get('TAIEX_TR_RET'), np.float64), index=sim.dates).reindex(s.index).fillna(0).to_numpy()
    e = s.to_numpy() - tr; return pd.DataFrame({'x12': _roll(e, 252), 'x6': _roll(e, 126)}, index=s.index)


def judge(X):
    """X：每日 x12、x6。最後一個月（還沒看到下個月資料）只當暫估，不計入連續次數。"""
    per = X.index.to_period('M'); g = X.groupby(per).tail(1); fin = g.iloc[:-1]; now = X.iloc[-1]
    c = 0; cool = -1; fired = None
    for i, (dt, v) in enumerate(fin.x12.items()):
        c = c + 1 if (np.isfinite(v) and v < T12) else 0
        if c >= NCON and i > cool:
            cool = i + COOL
            if dt >= FIRST: fired = dt                     # 規則定案前的歷史觸發不亮燈
    last = fin.iloc[-1]
    if fired is not None and len(fin) - 1 - list(fin.index).index(fired) <= COOL: lamp, act = '紅燈', '失效警報：停止投入新資金，並請 Claude 啟動獨立複核；是否降部位由你決定（不自動減碼）。'
    elif c: lamp, act = '黃燈', f'12 個月超額已連續 {c} 個月底低於門檻（滿 {NCON} 次才是警報）。目前不必動作。'
    elif last.x6 < T6: lamp, act = '黃燈', '回撤警示：只標記，不必動作。'
    else: lamp, act = '正常', '不必動作。'
    rows = [dict(月底=str(k.date()), 超額12=round(float(r.x12), 4), 超額6=round(float(r.x6), 4), 狀態='低於門檻' if r.x12 < T12 else ('回撤警示' if r.x6 < T6 else '正常')) for k, r in fin.tail(12).iterrows()]
    return dict(燈號=lamp, 說明=act, 連續次數=c, 門檻12=T12, 門檻6=T6, 月底=str(fin.index[-1].date()), 超額12=round(float(last.x12), 4), 超額6=round(float(last.x6), 4),
                暫估日=str(X.index[-1].date()), 暫估12=round(float(now.x12), 4), 暫估6=round(float(now.x6), 4), 最近警報=str(fired.date()) if fired is not None else None, 明細=rows)


def _git(root, *a):
    r = subprocess.run(['git', '-C', str(root), *a], capture_output=True, creationflags=NOWIN)
    if r.returncode: raise RuntimeError(r.stderr.decode('utf-8', 'replace').strip()[-200:])
    return r.stdout


def _wide(src):
    d = pd.read_parquet(src); d = d[d.security_key.notna() & d.security_key.ne('')]; m = pd.to_datetime(d.period_end).dt.to_period('M')
    W = d.assign(m=m, security_key=d.security_key.astype(str)).pivot_table(index='m', columns='security_key', values='revenue', aggfunc='last').astype(float)
    W = W.reindex(pd.period_range(W.index.min(), W.index.max(), freq='M')); W[W <= 0] = np.nan; return W


def _r4(W, m, keys):
    """營收創高 R4（與 M-120 同式），只算第 m 月。"""
    if m not in W.index: return np.full(len(keys), np.nan)
    s3 = W.loc[m - 30:m].rolling(3, min_periods=3).sum()
    with np.errstate(all='ignore'): return (s3 / s3.shift(1).rolling(24, min_periods=12).max() - 1).loc[m].reindex(keys).to_numpy(np.float64)


def _list(sim, t, r):
    """與 FullSim.pool／lists 相同，只把營收因子換成 r。"""
    P = sim.S['pool']; jj = np.nonzero(sim.U[t] & np.isfinite(r))[0]
    if len(jj) <= P.get('min_universe', 50): return set()
    c = jj[r[jj] >= np.quantile(r[jj], 1 - P['top_pct'])]
    for f, A in sim.FF:
        v = A[t, c]; c = c[np.isfinite(v) & ((v < f['value']) if f['kind'] == 'lt' else (v >= f['value']))]
    return set(int(x) for x in c)


def revenue(sim, B, root):
    d = sim.dates; rd = [t for t in sim.rd if d[t] >= FIRST]
    if not rd: return dict(說明='還沒有 2026-12 之後的換股日。', 明細=[])
    keys = np.asarray(B.keys).astype(str); W1 = _wide(root / REV); nm = B.P['meta']['name'].astype(str).to_numpy() if 'name' in B.P['meta'] else B.sid
    com = [x.split(' ', 1) for x in _git(root, 'log', '--since=2026-11-15', '--format=%H %cI', '--', REV).decode().split('\n') if x]
    com = [(h, pd.Timestamp(c).tz_convert('Asia/Taipei').tz_localize(None)) for h, c in com]      # 新 → 舊
    rows = []
    for t in rd:
        nx = d[t + 1] if t + 1 < len(d) else d[t] + pd.offsets.BDay(1); cut = nx + pd.Timedelta(hours=9)
        h = next(((a, b) for a, b in com if b < cut), None)
        if h is None: rows.append(dict(換股日=str(d[t].date()), 快照='找不到', 合格='否')); continue
        m = d[t].to_period('M') - 1; W0 = _wide(io.BytesIO(_git(root, 'show', f'{h[0]}:{REV}')))
        a, b = _list(sim, t, _r4(W0, m, keys)), _list(sim, t, _r4(W1, m, keys))
        if b != set(int(x) for x in sim.lists(t)): raise RuntimeError(f'{d[t].date()} 自我核對不符：營收重算的名單與引擎名單不同（面板與 tw-data 不是同一天的資料？請按「更新資料並執行」）')
        uk = keys[sim.U[t]]; ix = [x for x in pd.period_range(m - 26, m, freq='M')]
        p, q = W0.reindex(index=ix, columns=uk).to_numpy(), W1.reindex(index=ix, columns=uk).to_numpy(); both = np.isfinite(p) & np.isfinite(q)
        fresh = h[1].normalize() >= d[t]; aged = (d[-1] - d[t]).days >= WAIT; n = max(len(a), len(b))
        rows.append(dict(換股日=str(d[t].date()), 快照=f'{h[1]:%Y-%m-%d %H:%M}', 當時檔數=len(a), 現在檔數=len(b), 相同=len(a & b), 重疊率=round(len(a & b) / n, 4) if n else None,
                         只在當時='、'.join(f'{B.sid[j]} {nm[j]}' for j in sorted(a - b)) or '—', 只在現在='、'.join(f'{B.sid[j]} {nm[j]}' for j in sorted(b - a)) or '—',
                         營收被改筆數=int((both & (p != q)).sum()), 當時未公布=int((~np.isfinite(p[-1]) & np.isfinite(q[-1])).sum()),
                         合格='是' if fresh and aged else ('否（當晚未更新）' if not fresh else f'等待中（滿 {WAIT} 天才算）')))
    ok = [r['重疊率'] for r in rows if r['合格'] == '是' and r.get('重疊率') is not None]
    if len(ok) < NEED: msg = f'累積中：合格 {len(ok)}／{NEED} 個月。不必動作。'
    else: av = float(np.mean(ok[:NEED])); msg = f'前 {NEED} 個合格月平均重疊 {av:.1%} → ' + ('≥ 95%，影響小：請告訴 Claude「M-485 結案」。' if av >= OKR else '低於 95%：請告訴 Claude「M-485 未達標」。')
    return dict(說明=msg, 合格月數=len(ok), 需要月數=NEED, 明細=rows[::-1])


def check(sim, B, root):
    """兩項各自獨立：一項失敗不影響另一項，也不影響帳本。"""
    out = {}
    for k, f in (('健康', lambda: judge(excess(sim, B))), ('營收', lambda: revenue(sim, B, root))):
        try: out[k] = f()
        except Exception as ex: out[k] = {'錯誤': f'{type(ex).__name__}：{ex}'}
    out['文字'] = text(out, str(sim.dates[-1].date())); return out


def text(o, day):
    p = lambda x: '—' if x is None or x != x else f'{x:+.1%}'
    L = [f'# X1 主候選每月檢查（資料日期 {day}）', '', '## 1. 策略健康檢查（M-483）']; h = o['健康']
    if '錯誤' in h: L.append('計算失敗：' + h['錯誤'])
    else:
        L += [f"**{h['燈號']}**：{h['說明']}", f"- {h['月底']} 月底：12 個月超額 {p(h['超額12'])}（門檻 {p(T12)}，連續 {h['連續次數']}／{NCON} 次）、6 個月超額 {p(h['超額6'])}（警示 {p(T6)}）",
              f"- 本月暫估（{h['暫估日']}，不計入判定）：12 個月 {p(h['暫估12'])}、6 個月 {p(h['暫估6'])}", '', '| 月底 | 12 個月超額 | 6 個月超額 | 狀態 |', '|---|---|---|---|']
        L += [f"| {r['月底']} | {p(r['超額12'])} | {p(r['超額6'])} | {r['狀態']} |" for r in reversed(h['明細'])]
    L += ['', '## 2. 營收更正檢查（M-485）']; r = o['營收']
    if '錯誤' in r: L.append('計算失敗：' + r['錯誤'])
    else:
        L.append(r['說明'])
        if r['明細']:
            c = ['換股日', '快照', '當時檔數', '現在檔數', '相同', '只在當時', '只在現在', '營收被改筆數', '當時未公布', '合格']
            L += ['', '| ' + ' | '.join(c) + ' |', '|' + '---|' * len(c)] + ['| ' + ' | '.join(str(x.get(k, '—')) for k in c) + ' |' for x in r['明細']]
    return '\n'.join(L) + '\n'

# M-484 補充檢查（觀察）：tw-data main 每日快照之間，FinMind 月營收有沒有在公布後變動。只印檔數與幅度，不印代碼與數值。
# 用法：在 tw-data 目錄先 git fetch --depth=60 origin main，再 python M484_snap.py <tw-data 路徑>
import io, subprocess, sys
import pandas as pd
R = sys.argv[1]; F = 'staged/TaiwanStockMonthRevenue/2026.parquet'; K = ['stock_id', 'revenue_year', 'revenue_month']
g = lambda *a: subprocess.run(['git', '-C', R, *a], capture_output=True, check=True).stdout
prev = None; ch = []
for c in reversed(g('log', '--format=%h', 'origin/main', '--', F).decode().split()):
    s = pd.read_parquet(io.BytesIO(g('show', f'{c}:{F}'))).drop_duplicates(K, keep='last').set_index(K).revenue
    if prev is not None:
        i = s.index.intersection(prev.index); a, b = s[i], prev[i]; m = a.to_numpy() != b.to_numpy()
        ch += [(y, mo, abs(x / z - 1) if z else None) for (_, y, mo), x, z in zip(i[m], a[m], b[m])]
    prev = s
d = pd.DataFrame(ch, columns=['年', '月', '幅度']); print(d.groupby(['年', '月']).幅度.agg(['size', 'median', 'max']))

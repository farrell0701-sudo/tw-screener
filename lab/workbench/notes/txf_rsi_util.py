"""RSI（Wilder 平滑，同 MultiCharts 內建 RSI）；O-210、O-211 共用"""
import numpy as np
def rsi(c, k):
    d = np.diff(c, prepend=c[0]); u, v = np.maximum(d, 0), np.maximum(-d, 0); a = b = 0.; r = np.full(len(c), 50.)
    for t in range(1, len(c)):
        a, b = ((u[1:k + 1].mean(), v[1:k + 1].mean()) if t == k else ((a * (k - 1) + u[t]) / k, (b * (k - 1) + v[t]) / k) if t > k else (0., 0.)); r[t] = 100 * a / (a + b) if a + b > 0 else 50.
    return r

# 盲度表：掃描登記簿，推定每筆登記用到的資料區塊與主題，輸出 lab/BLINDNESS.md 與 lab/tools/blindness.json。
# 推定規則是關鍵字啟發式；人工更正寫在 OVERRIDE（優先）。用法：python lab/tools/blindness.py
import re, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; REG = ROOT / 'lab' / 'registry'
TOPICS = [  # (主題, 標題關鍵字) 依序比對，先中先贏
    ('書中規則', ['書中', '鐘擺']),
    ('大盤閘門／多空點', ['閘門', '多空點', '空頭辨識', '週 RSI', '週 EMA', '大盤轉折', '避險', '期貨', '大盤自身', '喇叭', '200 日線', '200MA', '空頭模式', '轉弱廣度', '空頭時', '大盤空頭', '空頭與反彈', 'Candle Profile', '權值股主導', '權值股領漲', '權值股池']),
    ('出場／停損', ['出場', '停損', '停利', '保本', '死錢', '浮盈', '分批停利', '持有中']),
    ('營收', ['營收', 'R4', 'R5', 'R6', 'E4']),
    ('籌碼', ['籌碼', '散戶', '大戶', '外資', '投信', '法人', '融資', '借券', '當沖', 'B4', '三支合成', '慢資訊']),
    ('回檔', ['回檔', 'DTLD']),
    ('位置／退潮（POS、DH）', ['POS', 'DH', '退潮', '套牢', '高點遠', '急漲後回落', '回撤 <', '深回撤', '獨跌']),
    ('波動／安靜／ATR', ['安靜', 'QUIET', 'ATR', '速度', '快速成功', '太抖']),
    ('均線狀態／過熱／最陡', ['均線', '斜率', '最陡', '過熱', '120', '發散', '脈衝', 'MACD']),
    ('突破／V4.1 事件', ['突破', '三關', '訊號數', 'V4.1 事件']),
    ('估值／財報／品質', ['估值', '淨值比', '財報', '毛利', 'Q5', '品質', '綜合損益']),
    ('組合結構／報酬拆解', ['拆解', 'beta', 'alpha', '資金比例', '權重', '邊際', '互補', '加碼', '分批', '新倉', '條件減法', '子策略', '集中', '相關', '堆疊', '交易紀錄', '贏家', '股池的基本', '生命週期', '對稱', '進場位置', '進場狀態', '買在什麼位置', '預選', '遞補', '十分位']),
]
OVERRIDE = {   # 人工更正（優先於關鍵字推定）
    'M-152': dict(topic='大盤閘門／多空點'), 'L-113': dict(topic='組合結構／報酬拆解'),
    'M-203': dict(topic='位置／退潮（POS、DH）'), 'L-134': dict(topic='位置／退潮（POS、DH）'),
    'L-147': dict(topic='組合結構／報酬拆解'),
    'M-497': dict(topic='營收', recent=False), 'M-498': dict(topic='估值／財報／品質', recent=False), 'M-499': dict(topic='營收', recent=False), 'M-501': dict(topic='營收', recent=False), 'M-502': dict(topic='營收', parity='全', recent=False),   # 登記寫明報酬止於 2024-11-24；保留集未打開
    'M-500': dict(topic='組合結構／報酬拆解', recent=False),   # 黃金期貨；只讀到 2015-12-31，2016 年以後與保留集未打開
}
COLS = ['奇數 2005–15', '奇數 2016–24.11', '偶數 2005–15', '偶數 2016–24.11', '最近兩年 2024.11–26.11', '前瞻 2026.11.14 起']


def entries():
    out = []
    for f in ('registry_M.md', 'registry_L.md'):
        t = (REG / f).read_text(encoding='utf-8')
        ms = list(re.finditer(r'^#{2,4}\s*([ML]-\d+[A-Z]?)(.*)$', t, re.M))
        for i, m in enumerate(ms):
            eid, title = m.group(1), m.group(2).strip()
            if re.match(r'(結果|實作細節|補充)', title.lstrip('：: ')) or title.startswith('結果') or '結果（' in title[:6]: continue
            body = t[m.end(): ms[i + 1].start() if i + 1 < len(ms) else len(t)]
            out.append((eid, title, body))
    seen = {}; [seen.setdefault(e[0], e) for e in out]       # 同編號只取第一次（登記本身）
    return list(seen.values())


def classify(eid, title, body):
    head = (title + body[:600])
    topic = next((tp for tp, kws in TOPICS if any(k in title for k in kws)), None) or \
            next((tp for tp, kws in TOPICS if any(k in body[:400] for k in kws)), '其他')
    idx = ('大盤單一序列' in head) or ('指數層' in head) or (topic == '大盤閘門／多空點' and eid.startswith('M') and '代碼' not in head)
    if eid.startswith('L'): parity, role = '全', '組合回測'
    elif idx: parity, role = '全', '大盤序列'
    elif '偶數' in title or ('確認集' in title and '奇數' not in title) or 'PARITY=0' in head: parity, role = '偶', '確認'
    elif '奇數' in head and '奇偶合併' not in head: parity, role = '奇', '探索'
    else: parity, role = '全', '描述（全部代碼）'
    excl = any(k in head for k in ('排除 2024-11-25', '排除最近兩年', '研究期間到 2024-11', '研究期到 2024-11', '～2024-11-24', '2024-11-24）', '到 2024-11-13'))
    recent = not excl
    if '保留期' in head or '最近兩年驗收' in head: recent = True
    early = not any(k in head for k in ('只看 2016', '2016 起才'))
    o = OVERRIDE.get(eid, {})
    return dict(id=eid, title=title[:90], topic=o.get('topic', topic), parity=o.get('parity', parity), role=role,
                early=o.get('early', early), recent=o.get('recent', recent))


def cells(r):
    c = set(); par = ['奇', '偶'] if r['parity'] == '全' else [r['parity']]
    for p in par:
        pre = '奇數' if p == '奇' else '偶數'
        if r['early']: c.add(f'{pre} 2005–15')
        c.add(f'{pre} 2016–24.11')
    if r['recent']: c.add('最近兩年 2024.11–26.11')
    return c


def main():
    R = [classify(*e) for e in entries()]
    topics = [t for t, _ in TOPICS] + ['其他']
    M = {t: {c: [0, 0] for c in COLS} for t in topics}            # [M 系列筆數, L 系列筆數]
    for r in R:
        for c in cells(r): M[r['topic']][c][0 if r['id'].startswith('M') else 1] += 1
    (ROOT / 'lab' / 'cache' / 'blindness.json').write_text(json.dumps(dict(cols=COLS, topics=topics, matrix=M, entries=R), ensure_ascii=False, indent=0), encoding='utf-8')
    L = ['# 盲度表（主題 × 資料區塊）\n', '由 `python lab/tools/blindness.py` 自動產生（關鍵字推定，人工更正寫在 OVERRIDE）。格內「M 筆／L 筆」＝用到該區塊的登記數。',
         'L 系列（組合回測）一律算用到全部代碼與全部期間（主判準含 2021–26）。M-001～M-075、L-001～L-095 為舊引擎與舊資料時期，未列入。',
         '**前瞻 2026.11.14 起：尚未使用，只用來驗收（CLAUDE.md 第 3 節）。**\n',
         '| 主題 | ' + ' | '.join(COLS) + ' | 登記數 |', '|' + '---|' * (len(COLS) + 2)]
    for t in topics:
        n = sum(1 for r in R if r['topic'] == t)
        if not n: continue
        L.append(f'| {t} | ' + ' | '.join(('—' if v == [0, 0] else f'{v[0]}／{v[1]}') for v in M[t].values()) + f' | {n} |')
    L += ['', '## 逐筆推定（有誤請更正 OVERRIDE）\n', '| 編號 | 主題 | 代碼 | 角色 | 含 2005–15 | 含最近兩年 | 標題 |', '|---|---|---|---|---|---|---|']
    for r in R: L.append(f"| {r['id']} | {r['topic']} | {r['parity']} | {r['role']} | {'✓' if r['early'] else ''} | {'✓' if r['recent'] else ''} | {r['title']} |")
    (ROOT / 'lab' / 'BLINDNESS.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L[:5 + len(topics) + 1]))
    print('其他：', [r['id'] + r['title'][:30] for r in R if r['topic'] == '其他'])


if __name__ == '__main__': main()

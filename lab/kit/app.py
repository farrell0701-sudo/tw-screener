# 模擬交易電腦程式：在自己電腦上開一個本機網頁介面（只聽 127.0.0.1，不連外網）。
# 用法：python lab/kit/app.py（Windows 可直接雙擊 lab\kit\app.bat）。瀏覽器會自動打開 http://127.0.0.1:8765
# 功能：一鍵更新資料並執行所有帳本、看總覽／明天的單／持股／資金曲線／月報酬／交易紀錄、登記預計投入或取出的資金、開啟 Excel。
# 設定（帳本清單、tw-data 位置）存在 使用者家目錄/tw-sim/app.json；帳本資料夾一律放在 tw-screener 之外（公開 repo）。
# 只用 Python 標準函式庫；計算仍由 lab/kit/live.py 執行（與回測同一套引擎）。
import json, os, sys, subprocess, threading, webbrowser, csv, io, traceback, datetime, socket
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

KIT = Path(__file__).resolve().parent; REPO = KIT.parent.parent
HOME = Path(os.environ.get('TWSIM_HOME', Path.home() / 'tw-sim')); CONF = HOME / 'app.json'
PORT = int(os.environ.get('TWSIM_PORT', 8765))
DEFAULT = {'tw_data': '', 'books': [
    {'名稱': '主候選（X ∩ 距 52 週高 ≤ 5%）', '資料夾': str(HOME / 'x_dh5'), '設定檔': 'x_dh5', '開始日': '2026-11-11', '資金': 300000},
    {'名稱': 'X 原版', '資料夾': str(HOME / 'x'), '設定檔': 'x', '開始日': '2026-11-11', '資金': 300000}]}
JOB = {'running': False, 'log': [], 'ok': None}
SRV = None
WIN = sys.platform.startswith('win')
PY = sys.executable                                                 # 桌面捷徑用 pythonw.exe（無視窗）啟動；子程序改用同資料夾的 python.exe
if PY.lower().endswith('pythonw.exe') and Path(PY[:-5] + '.exe').exists(): PY = PY[:-5] + '.exe'
NOWIN = 0x08000000 if WIN else 0                                    # CREATE_NO_WINDOW：計算時不跳黑色視窗
if sys.stdout is None: sys.stdout = open(os.devnull, 'w', encoding='utf-8')   # pythonw 沒有輸出視窗
if sys.stderr is None: sys.stderr = open(os.devnull, 'w', encoding='utf-8')
LOG = HOME / 'app.log'                                              # 出錯紀錄：程式意外結束時看這個檔


def logf(msg):
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        with open(LOG, 'a', encoding='utf-8') as fh: fh.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
    except Exception: pass


def _hook(t, v, tb): logf('未預期錯誤：' + ''.join(traceback.format_exception(t, v, tb)))
sys.excepthook = _hook
threading.excepthook = lambda a: _hook(a.exc_type, a.exc_value, a.exc_traceback)


def load_conf():
    if CONF.exists(): return json.loads(CONF.read_text(encoding='utf-8'))
    HOME.mkdir(parents=True, exist_ok=True); CONF.write_text(json.dumps(DEFAULT, ensure_ascii=False, indent=1), encoding='utf-8'); return DEFAULT


def save_conf(c):
    for b in c['books']:
        p = Path(b['資料夾']).expanduser().resolve()
        if p == REPO or REPO in p.parents: raise ValueError(f"帳本資料夾不可放在 tw-screener 裡（公開 repo）：{p}")
    HOME.mkdir(parents=True, exist_ok=True); CONF.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding='utf-8')


def env(c):
    e = dict(os.environ, LAB_CACHE=str(REPO / 'lab' / 'cache' / 'live'), TWDATA_LIVE='1', PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    e['TWDATA'] = c.get('tw_data') or os.environ.get('TWDATA') or str(REPO.parent / 'tw-data')
    if os.environ.get('TWSIM_RESEARCH') == '1':                     # 測試用：沿用研究面板，不切到實盤快取
        for k in ('LAB_CACHE', 'TWDATA_LIVE', 'TWDATA'): e.pop(k, None)
        e.update({k: v for k, v in os.environ.items() if k in ('LAB_CACHE', 'TWDATA')})
    return e


def run_job(build):
    c = load_conf(); JOB.update(running=True, log=[], ok=None); ok = True
    logf(f'開始執行（更新資料={build}）')
    def sh(args, label):
        JOB['log'].append(f'▶ {label}')
        p = subprocess.run([PY] + args, cwd=REPO, env=env(c), capture_output=True, text=True, encoding='utf-8', errors='replace', creationflags=NOWIN)
        tail = (p.stdout or '').strip().splitlines()[-3:] + (p.stderr or '').strip().splitlines()[-8:]
        JOB['log'].extend('   ' + x for x in tail if x.strip())
        JOB['log'].append('   完成' if p.returncode == 0 else f'   失敗（代碼 {p.returncode}）'); return p.returncode == 0
    try:
        if build:
            ok &= sh(['lab/data/panel.py'], '建立資料面板（讀 tw-data，約數分鐘）')
            ok = ok and sh(['lab/core/feat.py', 'AF'], '計算特徵')
        if ok:
            for b in c['books']:
                folder = Path(b['資料夾']).expanduser(); args = ['lab/kit/live.py', '--book', str(folder), '--spec', b['設定檔']]
                if not (folder / 'state.json').exists(): args += ['--start', b['開始日'], '--capital', str(b['資金'])]
                if b.get('實際價回填'): args += ['--use-actual']
                ok &= sh(args, f"帳本：{b['名稱']}")
    except BaseException as ex:
        JOB['log'].append(f'錯誤：{ex}'); ok = False; logf('執行錯誤：' + traceback.format_exc())
    JOB.update(running=False, ok=ok)
    try: (HOME / 'last_run.log').write_text('\n'.join(JOB['log']), encoding='utf-8')
    except Exception: pass
    logf('執行結束：' + ('成功' if ok else '有步驟失敗（見 last_run.log）'))


FIELDS = ['日期', '類型', '金額', '備註']


def flows_path(i): return Path(load_conf()['books'][i]['資料夾']).expanduser() / 'cashflows.csv'


def read_flows(i):
    f = flows_path(i)
    if not f.exists(): return []
    return list(csv.DictReader(io.StringIO(f.read_text(encoding='utf-8-sig'))))


def write_flows(i, rows):
    f = flows_path(i); f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); [w.writerow({k: r.get(k, '') for k in FIELDS}) for r in rows]


def open_path(p):
    p = str(p)
    if sys.platform.startswith('win'): os.startfile(p)
    elif sys.platform == 'darwin': subprocess.Popen(['open', p])
    else: subprocess.Popen(['xdg-open', p])


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0); return json.loads(self.rfile.read(n) or b'{}')

    def do_GET(self):
        u = urlparse(self.path).path.strip('/').split('/')
        try:
            if u == ['']: return self._send(200, (KIT / 'app.html').read_bytes(), 'text/html; charset=utf-8')
            if u == ['api', 'ping']: return self._send(200, {'ok': True})
            if u == ['api', 'config']: return self._send(200, load_conf())
            if u == ['api', 'run']: return self._send(200, JOB)
            if u[:2] == ['api', 'book']:
                f = Path(load_conf()['books'][int(u[2])]['資料夾']).expanduser() / 'summary.json'
                return self._send(200, json.loads(f.read_text(encoding='utf-8')) if f.exists() else {'錯誤': '這個帳本還沒有結果：先按「更新資料並執行」。'})
            if u[:2] == ['api', 'flows']: return self._send(200, read_flows(int(u[2])))
        except Exception as ex: logf('GET 錯誤：' + traceback.format_exc()); return self._send(500, {'錯誤': str(ex)})
        self._send(404, {'錯誤': '找不到'})

    def do_POST(self):
        u = urlparse(self.path).path.strip('/').split('/')
        try:
            if u == ['api', 'run']:
                if JOB['running']: return self._send(409, {'錯誤': '正在執行中'})
                b = self._body(); threading.Thread(target=run_job, args=(bool(b.get('build', True)),), daemon=True).start(); return self._send(200, {'ok': True})
            if u == ['api', 'config']: save_conf(self._body()); return self._send(200, {'ok': True})
            if u[:2] == ['api', 'flows']:
                b = self._body(); i = int(u[2])
                if b.get('類型') not in ('投入', '取出'): raise ValueError('類型只能是「投入」或「取出」')
                amt = float(str(b.get('金額', '')).replace(',', ''))
                if amt <= 0: raise ValueError('金額要大於 0')
                rows = read_flows(i); rows.append({'日期': b['日期'], '類型': b['類型'], '金額': f'{amt:.0f}', '備註': b.get('備註', '')})
                rows.sort(key=lambda r: r['日期']); write_flows(i, rows); return self._send(200, {'ok': True})
            if u[:2] == ['api', 'import']:                         # 匯入券商成交明細（交易帳號不保留）
                import base64, pandas as pd; sys.path.insert(0, str(KIT)); from broker import read_broker, merge
                b = self._body(); i = int(u[2]); new = read_broker(base64.b64decode(b['data']), b.get('name', 'x.xlsx'))
                f = Path(load_conf()['books'][i]['資料夾']).expanduser() / 'actual_fills.csv'; f.parent.mkdir(parents=True, exist_ok=True)
                old = pd.read_csv(f, dtype={'代碼': str, '日期': str}, encoding='utf-8-sig') if f.exists() else None
                n0 = 0 if old is None else len(old); allf = merge(old, new); allf.to_csv(f, index=False, encoding='utf-8-sig')
                return self._send(200, {'ok': True, '讀到': len(new), '新增': len(allf) - n0, '合計': len(allf)})
            if u[:2] == ['api', 'actual_clear']:
                f = Path(load_conf()['books'][int(u[2])]['資料夾']).expanduser() / 'actual_fills.csv'
                if f.exists(): f.unlink()
                return self._send(200, {'ok': True})
            if u[:2] == ['api', 'flows_delete']:
                i, k = int(u[2]), int(u[3]); rows = read_flows(i); rows.pop(k); write_flows(i, rows); return self._send(200, {'ok': True})
            if u == ['api', 'quit']:
                if JOB['running']: return self._send(409, {'錯誤': '正在計算中，請等完成後再結束'})
                self._send(200, {'ok': True}); logf('使用者按「結束程式」'); threading.Thread(target=SRV.shutdown, daemon=True).start(); return
            if u[:2] == ['api', 'open']:
                folder = Path(load_conf()['books'][int(u[2])]['資料夾']).expanduser()
                open_path(folder / '模擬交易.xlsx' if u[3] == 'xlsx' else folder); return self._send(200, {'ok': True})
        except Exception as ex: logf('POST 錯誤：' + traceback.format_exc()); return self._send(400, {'錯誤': str(ex)})
        self._send(404, {'錯誤': '找不到'})


def main():
    load_conf(); url = f'http://127.0.0.1:{PORT}/'
    global SRV
    try: srv = SRV = ThreadingHTTPServer(('127.0.0.1', PORT), H)
    except OSError as ex:
        try:                                                        # 已經開著：直接打開網頁就好
            import urllib.request; urllib.request.urlopen(url + 'api/ping', timeout=2).read()
            logf('程式已在執行，直接打開網頁'); print('程式已在執行，已打開網頁。')
            if os.environ.get('TWSIM_NOBROWSER') != '1': webbrowser.open(url)
            return
        except Exception: pass
        print(f'無法啟動：埠 {PORT} 被其他程式占用（{ex}）。'); logf(f'埠 {PORT} 被其他程式占用：{ex}'); return
    logf(f'啟動：{url}；Python {sys.version.split()[0]}；{sys.executable}')
    print(f'模擬交易程式已啟動：{url}')
    print('這個黑色視窗要一直開著（可以縮小）；關掉它或在網頁按「結束程式」即結束。')
    print('提醒：不要用滑鼠點這個視窗裡面（Windows 會暫停程式）；若不小心點了，按一下 Esc 即可恢復。')
    print('想要不出現黑色視窗：雙擊一次 lab\\kit\\install_shortcut.bat 建立桌面捷徑。')
    print(f'出錯紀錄：{LOG}')
    if os.environ.get('TWSIM_NOBROWSER') != '1': threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    except BaseException: logf('伺服器錯誤：' + traceback.format_exc()); raise
    logf('程式結束')


if __name__ == '__main__':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass
    main()

# 建立桌面捷徑「台股模擬交易」：雙擊即開啟模擬交易程式，不出現黑色視窗（用 pythonw.exe）。
# 用法：雙擊 lab\kit\install_shortcut.bat（只需做一次；搬動 tw-screener 資料夾或重裝 Python 後再做一次）。
import sys, os, base64, subprocess
from pathlib import Path

KIT = Path(__file__).resolve().parent; REPO = KIT.parent.parent
NAME = '台股模擬交易'


def main():
    if not sys.platform.startswith('win'): print('這支只在 Windows 使用。'); return 1
    py = Path(sys.executable); pyw = py.with_name('pythonw.exe')
    if not pyw.exists(): print(f'找不到 {pyw}，改用 python.exe（會出現黑色視窗）。'); pyw = py
    q = lambda s: str(s).replace("'", "''")
    ps = f"""
$d = [Environment]::GetFolderPath('Desktop')
$p = [Environment]::GetFolderPath('Programs')
foreach ($dir in @($d, $p)) {{
  $s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $dir '{NAME}.lnk'))
  $s.TargetPath = '{q(pyw)}'
  $s.Arguments = '"{q(KIT / 'app.py')}"'
  $s.WorkingDirectory = '{q(REPO)}'
  $s.IconLocation = '{q(KIT / 'app.ico')},0'
  $s.Description = 'X 線模擬交易（本機程式）'
  $s.Save()
}}
Write-Output $d
"""
    enc = base64.b64encode(ps.encode('utf-16-le')).decode()
    r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', enc],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0: print('建立失敗：', r.stderr.strip()); return 1
    print(f'完成：桌面與「開始」選單都已建立「{NAME}」捷徑（桌面位置：{r.stdout.strip()}）。')
    print('之後雙擊桌面的「台股模擬交易」即可開啟；用完在網頁右上角按「結束程式」。')
    return 0


if __name__ == '__main__':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass
    sys.exit(main())

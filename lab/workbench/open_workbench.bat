@echo off
REM Research workbench (Jupyter). Double-click in File Explorer. Keep this window open while using it.
set "WBDIR=%~dp0"
cd /d "%WBDIR%..\.."
python -c "import jupyterlab, matplotlib, tabulate" 2>nul || python -m pip install --user jupyterlab matplotlib tabulate
if not exist lab\cache\panel\info.json python lab\data\panel.py
cd /d "%WBDIR%"
python -m jupyter lab workbench.ipynb
pause

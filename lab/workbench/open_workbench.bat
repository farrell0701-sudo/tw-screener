@echo off
REM Research workbench (Jupyter). Double-click in File Explorer. Keep this window open while using it.
set "WBDIR=%~dp0"
cd /d "%WBDIR%..\.."
python -c "import jupyterlab" 2>nul || python -m pip install --user jupyterlab
python -c "import matplotlib, tabulate" 2>nul || python -m pip install --user matplotlib tabulate
if not exist lab\cache\panel\info.json python lab\data\panel.py
cd /d "%WBDIR%"
REM run as a module: works even when the pip Scripts folder is not on PATH
REM personal copy (git-ignored): outputs stay on this PC, never pushed
if not exist my_workbench.ipynb copy workbench.ipynb my_workbench.ipynb >nul
python -m jupyterlab my_workbench.ipynb
pause

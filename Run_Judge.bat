@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Run Setup.bat first.
) else (
  "venv\Scripts\python.exe" comfy_judge_loop.py %*
)
pause

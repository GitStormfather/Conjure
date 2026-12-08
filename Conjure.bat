@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\pythonw.exe" goto setup
if not exist "comfy_judge_settings.py" goto setup
start "" "venv\Scripts\pythonw.exe" comfy_judge_gui.py
exit /b
:setup
echo First run: starting the setup...
call "%~dp0Setup.bat"

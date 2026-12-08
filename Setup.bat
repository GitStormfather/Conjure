@echo off
rem Automated Judge setup: finds (or installs) Python, ComfyUI and LM Studio, then writes your settings.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\bootstrap.ps1"
if errorlevel 1 pause

@echo off
cd /d "%~dp0"
".\.venv\Scripts\python.exe" bench_real.py %*
pause
@echo off
cd /d "%~dp0"
".\.venv\Scripts\python.exe" benchmark_params.py
pause
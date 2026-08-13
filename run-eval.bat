@echo off
cd /d "%~dp0"
".\.venv\Scripts\python.exe" test_eval.py
pause

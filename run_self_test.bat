@echo off
cd /d "%~dp0"
if exist "..\.venv\Scripts\python.exe" (
  "..\.venv\Scripts\python.exe" scripts\self_test.py
) else (
  python scripts\self_test.py
)
pause

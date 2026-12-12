@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
start "" /min powershell -NoProfile -Command "for($i=0;$i -lt 60;$i++){try{Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/status|Out-Null;break}catch{Start-Sleep 1}};Start-Process http://127.0.0.1:8000"
".venv\Scripts\python.exe" bogaz_ai_server.py
pause

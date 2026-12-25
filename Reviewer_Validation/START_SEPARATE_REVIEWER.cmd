@echo off
cd /d "%~dp0"
python local_review_server.py --port 8766 --new-reviewer --open
pause

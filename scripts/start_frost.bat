@echo off
cd /d "%~dp0.."
call .venv\Scripts\activate.bat
set HF_HUB_OFFLINE=1
rem set MOOD_VOICE=0
rem set MOOD_TEXT=0
python frost.py >> logs\frost_startup.log 2>&1

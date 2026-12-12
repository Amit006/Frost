@echo off
cd /d "%~dp0.."
call .venv\Scripts\activate.bat
python frost.py >> logs\frost_startup.log 2>&1

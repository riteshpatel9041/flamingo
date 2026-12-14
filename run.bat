@echo off
title Flamingo
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo Flamingo is not set up yet. Running setup first...
  call setup.bat || exit /b 1
)
venv\Scripts\python.exe -m app
pause

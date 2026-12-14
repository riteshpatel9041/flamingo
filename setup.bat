@echo off
setlocal
title Flamingo - Setup
cd /d "%~dp0"
echo.
echo   ==============================================
echo     FLAMINGO setup  (free local AI clipper)
echo   ==============================================
echo.

rem ---- Python 3.12 (3.11-3.13 also work) -------------------------------
set "PY="
for %%V in (3.12 3.13 3.11) do (
  if not defined PY ( py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V" )
)
if not defined PY (
  echo [ERROR] Python 3.11-3.13 not found. Install Python 3.12 from https://www.python.org/downloads/
  echo         or run:  winget install Python.Python.3.12
  pause & exit /b 1
)
echo [1/5] Using %PY%

if not exist venv\Scripts\python.exe (
  echo [2/5] Creating virtual environment...
  %PY% -m venv venv || (echo [ERROR] venv failed & pause & exit /b 1)
) else (
  echo [2/5] Virtual environment already exists
)

echo [3/5] Installing Python packages (first time takes a few minutes)...
venv\Scripts\python.exe -m pip install --upgrade pip >nul
venv\Scripts\python.exe -m pip install -r requirements.txt || (echo [ERROR] pip install failed & pause & exit /b 1)

where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
  echo [4/5] NVIDIA GPU found - installing CUDA runtime for the local Whisper fallback...
  venv\Scripts\python.exe -m pip install -r requirements-gpu.txt || echo [WARN] GPU libraries failed; local Whisper will use the CPU.
) else (
  echo [4/5] No NVIDIA GPU detected - local Whisper will use the CPU.
)

echo [5/5] Downloading face-detection model and Hindi font...
venv\Scripts\python.exe scripts\fetch_assets.py

where ffmpeg >nul 2>&1
if %errorlevel% neq 0 (
  if not exist C:\ffmpeg\bin\ffmpeg.exe (
    echo.
    echo [WARN] FFmpeg not found. Install it with:  winget install Gyan.FFmpeg
    echo        then close and reopen this window.
  )
)
where node >nul 2>&1
if %errorlevel% neq 0 (
  where deno >nul 2>&1
  if errorlevel 1 (
    echo.
    echo [WARN] No JavaScript runtime found. YouTube links need one ^(else HTTP 403^). Install with:
    echo        winget install OpenJS.NodeJS.LTS
  )
)
echo.
echo Setup finished. Start Flamingo with run.bat
pause

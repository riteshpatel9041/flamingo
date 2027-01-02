@echo off
title Flamingo - Install
cd /d "%~dp0"
if not exist setup.bat goto notextracted
where winget >nul 2>&1
if errorlevel 1 goto nowinget

echo.
echo   This installs three free programs that Flamingo needs, if they are missing:
echo   Python 3.12, FFmpeg and Node.js. Then it sets up Flamingo.
echo   Going on means you accept the licence terms of these programs.
echo.
echo   It needs internet and can take 5 to 20 minutes.
echo   To stop, close this window.
echo.
pause

set "OK=--accept-package-agreements --accept-source-agreements"
py -3.12 -c "" >nul 2>&1 || py -3.13 -c "" >nul 2>&1 || py -3.11 -c "" >nul 2>&1 || winget install -e --id Python.Python.3.12 %OK%
where ffmpeg >nul 2>&1 || winget install -e --id Gyan.FFmpeg %OK%
where node >nul 2>&1 || winget install -e --id OpenJS.NodeJS.LTS %OK%

rem ---- let this window see the programs that were just installed ----
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine')+';'+[Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=%%P;%LOCALAPPDATA%\Programs\Python\Launcher"

call "%~dp0setup.bat"
exit /b

:notextracted
echo.
echo   Please extract the ZIP first: right-click it, choose "Extract All",
echo   then open the new folder and run INSTALL.bat there.
echo.
pause
exit /b 1

:nowinget
echo.
echo   Windows "App Installer" (winget) is missing. Install "App Installer" from the
echo   Microsoft Store, or follow step 2 in GUIDE.md, then run this file again.
echo.
pause
exit /b 1

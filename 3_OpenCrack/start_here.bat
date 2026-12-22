@echo off
rem Finds cracks in the images in put_images_here (OpenCrack).
rem If that folder is empty, the program asks for the path of an image or folder.
rem Images or folders can also be dropped on this file.
rem The first run installs them in %LOCALAPPDATA%\crack_opencrack.
setlocal DisableDelayedExpansion
title Crack detection - OpenCrack

set "HERE=%~dp0"
set "APP=%LOCALAPPDATA%\crack_opencrack"
set "VPY=%APP%\.venv\Scripts\python.exe"
set "CHECK=import sys,struct; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,13) and struct.calcsize('P') == 8))"

if not exist "%HERE%scripts\predict.py" goto not_extracted
if not exist "%HERE%models\opencrack_nnunet.onnx" goto not_extracted

if not exist "%APP%\requirements.txt" goto install
fc /b "%HERE%requirements.txt" "%APP%\requirements.txt" <nul >nul 2>&1
if errorlevel 1 goto install
"%VPY%" -c "import sys" <nul >nul 2>&1
if errorlevel 1 goto install
goto run

:install
set "PY="
py -3.13 -c "%CHECK%" <nul >nul 2>&1
if not errorlevel 1 set "PY=py -3.13"
if defined PY goto have_python
py -3.12 -c "%CHECK%" <nul >nul 2>&1
if not errorlevel 1 set "PY=py -3.12"
if defined PY goto have_python
py -3.11 -c "%CHECK%" <nul >nul 2>&1
if not errorlevel 1 set "PY=py -3.11"
if defined PY goto have_python
python -c "%CHECK%" <nul >nul 2>&1
if not errorlevel 1 set "PY=python"
if not defined PY goto no_python

:have_python
echo First run: installing the libraries. This needs the internet, about 300 MB of
echo disk space and 3 to 10 minutes. It can look stuck for a while.
echo Please keep this window open.
echo.
if not exist "%APP%" mkdir "%APP%"
if exist "%APP%\requirements.txt" del "%APP%\requirements.txt"
%PY% -m venv --clear "%APP%\.venv"
if errorlevel 1 goto install_failed
"%VPY%" -m pip install --disable-pip-version-check -r "%HERE%requirements.txt"
if errorlevel 1 goto install_failed
copy /y "%HERE%requirements.txt" "%APP%\requirements.txt" >nul
echo.
echo Installation finished.
echo.

:run
if not exist "%HERE%put_images_here" mkdir "%HERE%put_images_here"
echo Large photos can take several minutes each on a laptop. Library warnings are not errors.
echo.
"%VPY%" "%HERE%scripts\predict.py" --open --out "%HERE%results" %*
if %errorlevel%==3 goto closed
if not %errorlevel%==0 goto run_failed
echo.
echo Done. The results folder is open in File Explorer.
goto end

:not_extracted
echo Some files are missing next to this file.
echo Right-click the zip file, choose "Extract All", then use this file
echo inside the extracted folder.
goto end

:no_python
echo Python was not found. This program needs 64-bit Python 3.11, 3.12 or 3.13.
echo.
echo 1. Install version 3.13 from this address. Newer versions may not work:
echo    https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe
echo 2. Tick "Add python.exe to PATH" in the installer.
echo 3. Start this file again.
goto end

:install_failed
echo.
echo The installation did not finish. Check the internet connection and the free
echo disk space, then run this file again.
goto end

:run_failed
echo.
echo Something went wrong. The message above says what happened.

:end
echo.
pause

:closed

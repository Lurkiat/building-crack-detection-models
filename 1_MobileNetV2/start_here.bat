@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Crack detection - MobileNetV2
pushd "%~dp0"

if not exist "scripts\predict.py" goto not_extracted
if not exist "models\crack_mobilenetv2.keras" goto not_extracted

set "ENVDIR=%LOCALAPPDATA%\crack_mnv2"
set "PYEXE=%ENVDIR%\Scripts\python.exe"
set "TF_CPP_MIN_LOG_LEVEL=3"

if not exist "%PYEXE%" goto install
fc /b requirements.txt "%ENVDIR%\requirements.txt" <nul >nul 2>&1
if errorlevel 1 goto install

:run
if not exist "put_images_here" mkdir "put_images_here"
echo.
echo The first result can take about a minute.
echo WARNING and oneDNN lines from TensorFlow are not errors.
echo.
"%PYEXE%" scripts\predict.py --auto --open %*
if %errorlevel%==3 goto closed
if not %errorlevel%==0 goto failed
echo.
echo Done. The results folder is open in File Explorer.
goto end

:install
set "CHECK=import sys,struct; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)"
set "PY="
py -3.13 -c "%CHECK%" >nul 2>&1
if not errorlevel 1 set "PY=py -3.13"
if defined PY goto have_python
py -3.12 -c "%CHECK%" >nul 2>&1
if not errorlevel 1 set "PY=py -3.12"
if defined PY goto have_python
py -3.11 -c "%CHECK%" >nul 2>&1
if not errorlevel 1 set "PY=py -3.11"
if defined PY goto have_python
python -c "%CHECK%" >nul 2>&1
if not errorlevel 1 set "PY=python"
if defined PY goto have_python
goto no_python

:have_python
echo First run: installing the libraries. This is done once.
echo It needs the internet, about 2 GB of disk space and about 10 minutes.
echo It can look stuck for several minutes. Please keep this window open.
echo Folder: %ENVDIR%
echo.
%PY% -m venv "%ENVDIR%"
if errorlevel 1 goto install_failed
"%PYEXE%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto install_failed
copy /y requirements.txt "%ENVDIR%\requirements.txt" >nul
goto run

:no_python
echo Python was not found. This program needs 64-bit Python 3.11, 3.12 or 3.13.
echo.
echo 1. Install version 3.13 from this address. Newer versions do not work:
echo    https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe
echo 2. Tick "Add python.exe to PATH" in the installer.
echo 3. Start this file again.
goto end

:not_extracted
echo Some files are missing. Right-click the zip, choose "Extract All",
echo then use start_here.bat in the extracted folder.
goto end

:install_failed
echo.
echo The installation did not finish. Check the internet connection and the free
echo disk space, then start this file again. The error is shown above.
goto end

:failed
echo.
echo The images could not be checked. The error is shown above.

:end
echo.
popd
pause
exit /b

:closed
popd

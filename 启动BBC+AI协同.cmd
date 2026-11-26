@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"

set "PY="
if defined FGO_AI_PYTHON if exist "%FGO_AI_PYTHON%" set "PY=%FGO_AI_PYTHON%"
if not defined PY if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PY=%CONDA_PREFIX%\python.exe"
if not defined PY (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        echo %%I | findstr /i "WindowsApps" >nul || (
            if not defined PY set "PY=%%I"
        )
    )
)
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\python.exe" set "PY=%USERPROFILE%\miniconda3\python.exe"
if not defined PY if exist "C:\ProgramData\anaconda3\python.exe" set "PY=C:\ProgramData\anaconda3\python.exe"
if not defined PY if exist "D:\programs\anaconda3\python.exe" set "PY=D:\programs\anaconda3\python.exe"

echo ======================================================
echo   BBChannel + AI Co-Pilot Supervisor (bbc_supervisor)
echo ======================================================
if defined PY (
    echo [Python] %PY%
    "%PY%" bbc_supervisor.py %*
) else (
    echo [Python] py -3
    py -3 bbc_supervisor.py %*
)
if "%~1"=="" pause

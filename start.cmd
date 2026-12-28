@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Source-tree launcher. Do not let a Python launcher fetch a runtime.
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "RUNTIME="
set "SELECTOR="
set "RC=1"

pushd "%~dp0" || goto :error
if not exist "run.py" (
    echo Missing run.py. Keep this launcher with the project files.
    popd
    goto :error
)
if exist ".venv\Scripts\python.exe" call :probe ".venv\Scripts\python.exe"
if defined RUNTIME goto :run
for /f "delims=" %%P in ('where.exe $PATH:py.exe 2^>nul') do if not defined RUNTIME call :probe "%%P" -3
if defined RUNTIME goto :run
for /f "delims=" %%P in ('where.exe $PATH:python.exe 2^>nul') do if not defined RUNTIME call :probe "%%P"
if defined RUNTIME goto :run
for /f "delims=" %%D in ('powershell.exe -NoProfile -NonInteractive -Command "(Get-AppxPackage 'OpenAI.CodexPrimaryRuntime*').InstallLocation" 2^>nul') do if not defined RUNTIME call :probe "%%D\dependencies\python\python.exe"
if defined RUNTIME goto :run
echo No usable Python 3.10+ found. Check .venv, the Python launcher, or PATH.
popd
goto :error

:probe
rem Skip Windows Store execution aliases without activating them.
if /i "%~dp1"=="%LOCALAPPDATA%\Microsoft\WindowsApps\" exit /b 0
if not exist "%~1" exit /b 0
"%~1" %~2 -I -B -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 exit /b 0
set "RUNTIME=%~1"
set "SELECTOR=%~2"
exit /b 0

:run
if "%~1"=="" goto :web
"%RUNTIME%" %SELECTOR% -I -B -X utf8 run.py %*
goto :done

:web
"%RUNTIME%" %SELECTOR% -I -B -X utf8 run.py web --open

:done
set "RC=%errorlevel%"
popd
if "%RC%"=="0" exit /b 0

:error
echo KV Pool could not start or complete the requested operation.
echo For help, run start.cmd --help or python run.py --help in the project directory.
pause
exit /b %RC%

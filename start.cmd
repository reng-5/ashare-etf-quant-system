@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "APP_PYTHON=.venv\Scripts\python.exe"
if exist "%APP_PYTHON%" goto check_dependencies
if exist "work\.venv\Scripts\python.exe" (
    set "APP_PYTHON=work\.venv\Scripts\python.exe"
    goto check_dependencies
)

where py >nul 2>&1
if errorlevel 1 (
    python -m venv .venv || goto failed
) else (
    py -3 -m venv .venv || goto failed
)

:check_dependencies
"%APP_PYTHON%" -c "import app.streamlit_app, pyarrow" >nul 2>&1
if errorlevel 1 (
    echo Installing project dependencies...
    "%APP_PYTHON%" -m pip install -r requirements.txt || goto failed
)

set "STREAMLIT_SERVER_SHOW_EMAIL_PROMPT=false"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
"%APP_PYTHON%" -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 %*
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo Startup failed. Check the error above and use Python 3.11 or later.
pause
popd
exit /b 1

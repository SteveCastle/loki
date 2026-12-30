@echo off
setlocal
pushd "%~dp0.."
python -B scripts\train-video-concept.py %*
set "RESULT=%ERRORLEVEL%"
popd
pause
exit /b %RESULT%

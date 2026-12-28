@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
"%~dp0AutoCFD\AutoCFD.exe" --version
if errorlevel 1 (
  echo Keep AutoCFD and its _internal directory together. See the local HTML guide.
  pause
  exit /b 1
)
echo.
echo   Paste commands from the local HTML guide, or try:
echo   .\AutoCFD\AutoCFD.exe case --help
echo   .\AutoCFD\AutoCFD.exe discover
echo.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NoLogo

@echo off
setlocal
title Mistral 5 Nano (95B-A7B) Server - Q8 Dense + Lossless MXFP4 + MTP K=1 + Vision (Port 4850)
cd /d "%~dp0"

set "MODEL_DIR=%~1"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%MISTRAL5_MODEL_DIR%"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%~dp0models\NemoChonk-Nano-95B-A7B-Preview"

if not exist "%MODEL_DIR%\params.json" (
  echo [ERROR] Model directory not found: "%MODEL_DIR%"
  echo Pass the path as an argument, or set MISTRAL5_MODEL_DIR, e.g.:
  echo   %~nx0 "path\to\NemoChonk-Nano-95B-A7B-Preview"
  echo Or download with: python tools\download_nano.py
  pause
  exit /b 1
)

echo Starting Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)...
echo Model:     %MODEL_DIR%
echo Mode:      Q8S DP4A dense + Lossless OCP MXFP4 experts, MTP K=1, Pixtral Vision, 64K ctx
echo Defaults:  temp=1.0, top_p=1.0, min_p=0.005, effort=high
echo Listen:    0.0.0.0:4850 (http://127.0.0.1:4850/v1)
echo.

"%~dp0build\mistral5.exe" serve ^
  -m "%MODEL_DIR%" ^
  --alias "mistral5-nano" ^
  --dense q8 ^
  --mtp-draft 1 ^
  --draft-vocab 65536 ^
  --vision ^
  --ctx 65536 ^
  --temp 1.0 ^
  --top-p 1.0 ^
  --min-p 0.005 ^
  --effort high ^
  --host 0.0.0.0 ^
  --port 4850

echo.
pause

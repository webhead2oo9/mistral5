@echo off
setlocal
title Mistral 5 Nano (95B-A7B) Server - Lossless BF16 Dense + MXFP4 + MTP K=1 + Vision (Port 4850)
cd /d "%~dp0"

set "MODEL_DIR=%~1"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%MISTRAL5_MODEL_DIR%"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%~dp0models\NemoChonk-Nano-95B-A7B-Preview"

if not exist "%MODEL_DIR%\params.json" (
  echo [ERROR] Model directory not found: "%MODEL_DIR%"
  echo Usage: %~nx0 "path\to\NemoChonk-Nano-95B-A7B-Preview"
  pause
  exit /b 1
)

echo Starting Mistral 5 Nano (Lossless BF16 Dense + Lossless OCP MXFP4 experts)...
echo Model:     %MODEL_DIR%
echo Local URL: http://127.0.0.1:4850/v1
echo.

"%~dp0build\mistral5.exe" serve ^
  -m "%MODEL_DIR%" ^
  --alias "mistral5-nano-bf16" ^
  --dense bf16 ^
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

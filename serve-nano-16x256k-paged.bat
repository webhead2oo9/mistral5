@echo off
setlocal
title Mistral 5 Nano (95B-A7B) - 16x 256K Paged PureLRU KV (~5.0 GiB KV VRAM, Port 4850)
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

echo Starting Mistral 5 Nano (16x 256K Paged PureLRU KV: ~5.0 GiB KV VRAM, ~17.0 GiB DDR5)...
echo Model:     %MODEL_DIR%
echo Mode:      16 live slots x 256K ctx (up to B=8 active/wave), INT8 idxK + GPU PureLRU + DDR5 Q8, Vision
echo Local URL: http://127.0.0.1:4850/v1
echo.

"%~dp0build\mistral5.exe" serve ^
  -m "%MODEL_DIR%" ^
  --alias "mistral5-nano-16x256k-paged" ^
  --slots 16 ^
  --ctx 262144 ^
  --dense q8 ^
  --kv paged ^
  --mtp-draft 1 ^
  --draft-vocab 65536 ^
  --vision ^
  --temp 1.0 ^
  --top-p 1.0 ^
  --min-p 0.005 ^
  --effort high ^
  --host 0.0.0.0 ^
  --port 4850

echo.
pause

@echo off
setlocal
title Mistral 5 Nano (95B-A7B) - 4x 256K Paged PureLRU KV (~1.4 GiB KV VRAM, Port 4850)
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

echo Starting Mistral 5 Nano (4x 256K Paged PureLRU KV: ~1.4 GiB KV VRAM, ~4.25 GiB DDR5)...
echo Model:     %MODEL_DIR%
echo Mode:      4 slots x 256K ctx, INT8 idxK + GPU PureLRU hot KV + pinned DDR5 Q8 backing, MTP K=1, Vision
echo Local URL: http://127.0.0.1:4850/v1
echo.

"%~dp0build\mistral5.exe" serve ^
  -m "%MODEL_DIR%" ^
  --alias "mistral5-nano-4x256k-paged" ^
  --slots 4 ^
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

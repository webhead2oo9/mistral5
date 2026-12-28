@echo off
setlocal EnableExtensions
title Mistral 5 Nano (95B-A7B) - Lazy 4x 256K Paged PureLRU + Auto-Unload (Port 4850)
cd /d "%~dp0"

set "MODEL_DIR="
set "FIRST_ARG=%~1"
if not "%FIRST_ARG%"=="" if not "%FIRST_ARG:~0,1%"=="-" (
  set "MODEL_DIR=%~1"
  shift
)
if "%MODEL_DIR%"=="" set "MODEL_DIR=%MISTRAL5_MODEL_DIR%"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%~dp0models\NemoChonk-Nano-95B-A7B-Preview"

set "EXTRA_ARGS="
:collect_args
if "%~1"=="" goto args_done
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto collect_args
:args_done

if not exist "%MODEL_DIR%\params.json" (
  echo [ERROR] Model directory not found: "%MODEL_DIR%"
  echo Pass the path as an argument, or set MISTRAL5_MODEL_DIR, e.g.:
  echo   %~nx0 "path\to\NemoChonk-Nano-95B-A7B-Preview"
  pause
  exit /b 1
)

echo Starting Mistral 5 Nano (Lazy 4x 256K Paged PureLRU, 0 MiB VRAM idle, 300s auto-unload)...
echo Model:     %MODEL_DIR%
echo Mode:      --lazy --idle-unload 300, 4 slots x 256K ctx, --kv paged, MTP K=1, lazy Vision
echo Local URL: http://127.0.0.1:4850/v1
echo.

"%~dp0build\mistral5.exe" serve ^
  -m "%MODEL_DIR%" ^
  --alias "mistral5-nano-256k" ^
  --slots 4 ^
  --ctx 262144 ^
  --dense q8 ^
  --kv paged ^
  --mtp-draft 1 ^
  --draft-vocab 65536 ^
  --vision ^
  --lazy ^
  --idle-unload 300 ^
  --temp 1.0 ^
  --top-p 1.0 ^
  --min-p 0.005 ^
  --effort high ^
  --host 0.0.0.0 ^
  --port 4850 %EXTRA_ARGS%

echo.
pause

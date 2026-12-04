@echo off
cd /d "%~dp0"
if exist "runs\efficientnet_b0_inicial\status.json" (
    type "runs\efficientnet_b0_inicial\status.json"
) else (
    echo Todavia no existe un registro de progreso.
)
pause

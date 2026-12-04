@echo off
cd /d "%~dp0"
echo Continuando EfficientNet-B0 hasta un total de 10 epocas.
echo Se conserva early stopping y no se utiliza el conjunto de prueba.
".venv\Scripts\python.exe" -u entrenar_analista2.py --model efficientnet_b0 --epochs 10 --device cpu --output-dir runs/efficientnet_b0_inicial --resume
if errorlevel 1 (
    echo No se pudo completar la ejecucion. Revisa el mensaje anterior.
) else (
    ".venv\Scripts\python.exe" exportar_avance_analista2.py
)
pause

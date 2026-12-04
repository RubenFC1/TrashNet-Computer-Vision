# Avance del Analista de Datos 2

Implementación de **EfficientNet-B0 y ResNet-50** para clasificar una imagen de un residuo en `cardboard`, `glass`, `metal`, `paper`, `plastic` o `trash`. El avance corresponde al 4 de diciembre de 2026. La tarea de este código es clasificación de imágenes; no localiza varios objetos ni produce cajas o máscaras.

Se trabaja en `modelo/efficientnet-resnet`, a partir del commit `d372d3c32a5ed98f2e567f060977392d3ad60bb3` del repositorio del equipo. El coordinador conserva la integración a `main`.

## Qué se entrega

- `entrenar_analista2.py`: entrenamiento compartido de ambas arquitecturas, validación, selección de checkpoint, gráficas y reanudación.
- `descargar_datos_analista2.py`: descarga y verificación oficiales sin regenerar las particiones ni la configuración.
- `test_analista2.py`: comprobaciones de aislamiento de test, integridad del protocolo, métricas, propagación hacia atrás y reanudación.
- `requirements-training.txt`: dependencias adicionales de entrenamiento.
- `notebooks/Analista2_Colab.ipynb`: alternativa para ejecutar el mismo código con una GPU de Colab.
- `docs/prompts/analista2_2026-12-04.md`: solicitud, especificación utilizada y correcciones registradas.
- `reports/analista2/`: evidencia ligera del avance, separada de los informes del coordinador.

## Protocolo que se conserva

Se lee `config.json` directamente: semilla 42, entrada RGB de 224 × 224, batch 32, AdamW con aprendizaje 0.0001, hasta 10 épocas, pesos explícitos ImageNet-1K V1 y pérdida CrossEntropyLoss ponderada. No se usa `DEFAULT`, porque para ResNet-50 seleccionaría otra versión de pesos.

Los 1 765 ejemplos de `train.csv` son la única fuente de los pesos de clase. Se calculan como `N_train / (6 * N_train_class)` y se comparan con la configuración. Las 378 imágenes de `val.csv` sirven para seleccionar el mejor F1 macro, con detención tras tres épocas sin mejora. **El entrenador no abre `test.csv` ni calcula resultados de prueba.**

En entrenamiento se aplica `RandomResizedCrop(scale=(0.8, 1.0))`, volteo horizontal de probabilidad 0.5 y normalización ImageNet. Validación usa exactamente `weights.transforms()`, que incluye un recorte central. EfficientNet usa interpolación bicúbica y ResNet bilineal según sus pesos. La salida tiene seis logits; CrossEntropyLoss recibe logits e índices enteros, sin aplicar Softmax antes de la pérdida.

## Decisiones que el archivo común no especifica

Se ajustan **todas las capas** desde la primera época. Se mantienen los valores predeterminados de AdamW (`weight_decay=0.01`, `betas=(0.9, 0.999)`, `eps=1e-8`), sin scheduler ni precisión mixta. El recorte usa `ratio=(3/4, 4/3)` y antialias. La mejora de F1 debe ser estricta, con `min_delta=0`; las divisiones indefinidas de precisión/recall se informan como cero.

Estas elecciones se registran en `manifest.json` y deben compartirse con el Analista 1 antes de afirmar que la comparación final es homogénea. El uso de la misma semilla ayuda a reproducir cada experimento; no garantiza números idénticos entre CPU, GPU o versiones diferentes.

## Ejecutar desde una instalación nueva

Desde la raíz del repositorio, preferentemente con Python 3.13 como indica el coordinador:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe descargar_datos_analista2.py
.\.venv\Scripts\python.exe -m unittest -v test_analista2
```

La primera orden de instalación es para CPU. Para una GPU NVIDIA, usar la distribución de PyTorch correspondiente a CUDA, o el cuaderno de Colab. Las variantes CPU/CUDA no deben mezclarse sin registrar el entorno.

La instalación local preparada en D utiliza Python **3.12.14**, PyTorch **2.9.1+cpu** y Torchvision **0.24.1+cpu**. Python 3.13 no estaba instalado en este equipo. Esto no modifica `config.json`; la diferencia de entorno se registra para que el equipo la conozca. El entorno de D ya tiene su propio ejecutable y no necesita activación.

### Primera corrida de EfficientNet

```powershell
.\.venv\Scripts\python.exe -u entrenar_analista2.py --model efficientnet_b0 --epochs 1 --device cpu --output-dir runs/efficientnet_b0_inicial
```

Una época recorre las **1 765 imágenes completas**, en 56 lotes, y después las 378 de validación. Es un resultado preliminar; no equivale a completar el protocolo de hasta 10 épocas. El último lote también se utiliza.

### Continuar hasta el límite común

```powershell
.\.venv\Scripts\python.exe -u entrenar_analista2.py --model efficientnet_b0 --epochs 10 --device cpu --output-dir runs/efficientnet_b0_inicial --resume
```

`--epochs 10` significa diez épocas en total, no diez adicionales. La reanudación recupera modelo, optimizador, contador de early stopping y estados aleatorios. No borra una ejecución existente. Si se interrumpe a mitad de época, se repite esa época desde el último `last.pt`; antes de finalizar la primera época todavía no hay checkpoint para reanudar.

### ResNet preparado para la siguiente comparación

```powershell
.\.venv\Scripts\python.exe -u entrenar_analista2.py --model resnet50 --epochs 10 --device auto --output-dir runs/resnet50_inicial
```

ResNet-50 requiere más recursos. Que su propagación hacia delante y hacia atrás pase las pruebas no significa que ya se haya entrenado sobre TrashNet.

## Dónde consultar los resultados

Cada carpeta de ejecución contiene:

| Archivo | Utilidad |
| --- | --- |
| `status.json`, `training.log` | Estado y progreso real de la ejecución |
| `manifest.json` | Configuración, versiones, firma SHA-256 de configuración/particiones/código, decisiones y dispositivo |
| `history.csv`, `history.json` | Pérdida, accuracy y F1 macro de cada época, con sus tiempos |
| `validation_best.json` | Resultados de la mejor época sobre validación |
| `per_class_best.csv` | Precisión, recall, F1 y soporte para cada una de las seis clases |
| `val_predictions_best.csv` | Predicción por imagen de validación |
| `confusion_matrix_best.csv`, `confusion_matrix_best.png` | Matriz de confusión con filas reales y columnas predichas |
| `curves.png` | Curvas de entrenamiento y validación |
| `best.pt` | Pesos seleccionados para inferencia y metadatos de clases |
| `last.pt` | Estado al final de la última época para continuar entrenando |

La pérdida reportada acumula las pérdidas y los pesos efectivos de todos los ejemplos; no promedia sin ponderar las medias de los lotes. Esto evita sesgos del último lote y del balance de clases.

Para el portavoz: `best.pt` contiene `model_name`, `model_state`, `config`, `signature` y `metrics`. Reconstruir con `build_model(model_name, None, 6)`, cargar `model_state`, aplicar el `weights.transforms()` correspondiente, activar `model.eval()` y usar `torch.inference_mode()`. El orden de salida es el de `config['dataset']['class_to_id']`. Softmax solo se aplica al presentar probabilidades, que no deben interpretarse como confianza calibrada.

## Compartir el avance

`dataset/`, `.venv/`, `.cache/`, `runs/`, `tmp/` y los archivos de pesos están excluidos de Git. Los resultados ligeros se copian a `reports/analista2/`. No subir la carpeta completa de ejecución ni el entorno.

En este avance no se envía ningún cambio a GitHub automáticamente. La rama local y el paquete ligero permiten revisar la contribución antes de publicarla. Cuando el usuario decida subirla, puede comprobar `git status`, confirmar los archivos de código/documentación/evidencia y enviar exclusivamente `modelo/efficientnet-resnet`. No modificar ni fusionar `main`.

Desde la carpeta local que conserva `.git`, los comandos de publicación son los siguientes. Requieren que tu cuenta tenga acceso de escritura al repositorio del equipo:

```powershell
git branch --show-current
git status --short
git add .gitignore README_ANALISTA2.md requirements-training.txt entrenar_analista2.py descargar_datos_analista2.py exportar_avance_analista2.py test_analista2.py Continuar_EfficientNet.cmd Ver_progreso.cmd docs notebooks reports/analista2
git diff --cached --stat
git commit -m "Prepara EfficientNet y ResNet con evidencia inicial de validacion"
git push -u origin modelo/efficientnet-resnet
```

El ZIP ligero no contiene el historial `.git`; sirve para compartir archivos o ejecutar el cuaderno. Para publicar, usa la carpeta de trabajo local de D o integra los archivos en un clon del repositorio. La integración a `main` corresponde al coordinador.

## Relación con la actividad y límites

La actividad adjunta pide extracción clásica de descriptores, un CSV y evidencia de regiones segmentadas además del módulo profundo. El diario previo contiene trabajo con TACO y Watershed. Este avance atiende la asignación actual del Analista 2 sobre TrashNet; no demuestra por sí solo que esos otros requisitos ya estén cumplidos. El portavoz tiene pendiente consultar con la profesora el cambio de enfoque.

El clasificador supone una imagen centrada en un residuo y categorías conocidas. Su desempeño en TrashNet no demuestra detección en calles, separación de varios objetos, reconocimiento de una imagen sin basura ni generalización a escenarios externos. La evaluación final de test se realizará cuando el equipo termine la selección de modelos.

## Referencias técnicas

- [Protocolo y datos del equipo](https://github.com/RubenFC1/TrashNet-Computer-Vision)
- [EfficientNet-B0 y sus pesos](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.efficientnet_b0.html)
- [ResNet-50 y sus pesos](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet50.html)
- [AdamW](https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html)
- [Versiones compatibles de PyTorch y Torchvision](https://pytorch.org/get-started/previous-versions/)

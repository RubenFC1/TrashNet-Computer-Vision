# TrashNet · Preparación del dataset

## Reproducir

Ejecuta estos comandos desde la raíz del proyecto con Python 3.13.

```powershell
python -m pip install -r requirements.txt
python preparar_trashnet.py
```

El script descarga el ZIP oficial de imágenes redimensionadas, verifica su SHA-256 y lo guarda en `dataset/dataset-resized.zip`. Extrae los JPEG originales del ZIP en `dataset/<clase>/`. Las siguientes ejecuciones reutilizan la descarga. Todo `dataset/` está excluido por `.gitignore`. Fuente [TrashNet de Gary Thung y Mindy Yang](https://github.com/garythung/trashnet).

## Integridad y particiones

El script verifica y decodifica cada imagen. Busca copias exactas con SHA-256 del archivo y de los píxeles RGB, y posibles duplicados con un hash visual horizontal y vertical de 128 bits. El criterio visual exige una distancia de Hamming de hasta 8 bits y una diferencia absoluta media de hasta 4 en miniaturas RGB de 32 × 32, sobre una escala de 0 a 255. Cada grupo con una sola etiqueta conserva una imagen. Si hay etiquetas contradictorias, se excluye el grupo completo. El filtro visual detecta coincidencias cercanas y su alcance se limita a esos umbrales. La fuente describe las fotos, pero carece de identificadores de objeto físico.

La partición se genera con semilla 42 y estratificación por clase. Se asignan los cupos enteros por restos mayores. Cada CSV de [splits/](splits/) tiene columnas `path,label,class_id`. Resuelve `path` a partir de la raíz del proyecto y usa `class_id` como objetivo entero. La correspondencia fija es `0 cardboard`, `1 glass`, `2 metal`, `3 paper`, `4 plastic`, `5 trash`.

## Resultados

Las 2 527 imágenes se decodificaron correctamente y todas miden 512 × 384 píxeles. Se detectaron tres pares exactos con etiquetas distintas y se excluyeron sus seis archivos de las particiones. El filtro visual arrojó cero pares adicionales. Una vez depurado el conjunto, `paper` representa el 23.56 % y `trash` el 5.43 %, una relación de 4.34 a 1.

| Clase | Originales | Utilizables | Entrenamiento | Validación | Prueba |
| --- | ---: | ---: | ---: | ---: | ---: |
| cardboard | 403 | 403 | 282 | 61 | 60 |
| glass | 501 | 498 | 349 | 75 | 74 |
| metal | 410 | 409 | 286 | 61 | 62 |
| paper | 594 | 594 | 416 | 89 | 89 |
| plastic | 482 | 480 | 336 | 72 | 72 |
| trash | 137 | 137 | 96 | 20 | 21 |
| **Total** | **2 527** | **2 521** | **1 765** | **378** | **378** |

Los tres CSV cubren todas las imágenes utilizables, incluyen las seis clases y no comparten rutas ni contenido exacto. Consulta las [estadísticas por clase](reports/class_stats.csv), el [registro de integridad](reports/integrity.csv), la [gráfica de distribución](reports/class_distribution.png) y la [cuadrícula de ejemplos de entrenamiento](reports/class_examples.png).

## Protocolo compartido

- Usa [config.json](config.json) para las tres arquitecturas. Define MobileNetV3-Large, EfficientNet-B0 y ResNet-50 con pesos explícitos ImageNet-1K V1, entrada de 224 × 224, PyTorch y Torchvision, semilla 42, batch de 32 y hasta 10 épocas iniciales.
- Entrena con AdamW, tasa de aprendizaje de 0.0001 y `CrossEntropyLoss`. Pasa los pesos como tensor en orden de `class_id`. Cada peso es `N_train / (6 * N_train_class)` y se calcula exclusivamente con el conteo de `train.csv`.
- Aplica el recorte aleatorio redimensionado y el volteo horizontal solo en entrenamiento. Convierte las imágenes a RGB y usa la normalización de los pesos como indica la configuración. Usa `weights.transforms()` en validación y prueba.
- Selecciona el mejor checkpoint por F1-macro de validación, con early stopping tras 3 épocas sin mejora. Reserva `test.csv` para la evaluación final. Reporta accuracy global y precision, recall y F1 por clase.

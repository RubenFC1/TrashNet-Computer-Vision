# TrashNet AI · Clasificación de residuos

Proyecto universitario de clasificación de imágenes en seis categorías mediante transferencia de aprendizaje. La aplicación Streamlit usa **MobileNetV3-Large V2** en CPU. **ResNet-50 V1** se conserva como respaldo local.

## Resultados del proyecto

MobileNetV3-Large V2 obtuvo **92,33 % de exactitud y 92,37 % de F1 macro de validación** en la época **8 de 10**. Fue el mayor F1 macro de validación del experimento V2. Con el modelo ya fijado, obtuvo **56,67 % de exactitud y 52,31 % de F1 macro** en la muestra externa reservada, con **34 aciertos de 60**. La referencia ResNet-50 V1 obtuvo 45,00 % de exactitud, 41,40 % de F1 macro y 27 aciertos. Ambos obtuvieron 0 de 10 aciertos en basura residual. [Resultados V2](reports/generalizacion_v2/RESULTADOS.md)

### Validación y prueba histórica de TrashNet · V1

| Arquitectura | Mejor época de 10 | Exactitud val. | F1 macro val. | Exactitud prueba | F1 macro prueba |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV3-Large | 7 | 91,53 % | 90,99 % | 91,53 % | 90,74 % |
| EfficientNet-B0 | 10 | 91,80 % | 90,43 % | 92,59 % | 91,01 % |
| **ResNet-50** | **7** | **93,39 %** | **92,22 %** | **92,59 %** | **91,79 %** |

ResNet-50 obtuvo el mayor F1 macro en validación. Sobre la prueba reservada acertó **350 de 378**. La confusión más frecuente fue cartón clasificado como papel, con seis casos. La [comparativa original del ZIP](reports/final/comparison.csv) conserva la precisión completa y los tiempos. También están disponibles las [curvas de ResNet-50](reports/final/resnet50/curves.png), su [matriz de prueba](reports/final/resnet50/test_matrix_normalizada.png), los [ejemplos de aciertos y errores](reports/final/resnet50/examples.png) y la [validación local en CPU](reports/final/validacion_cpu.csv). El resultado preliminar de EfficientNet-B0 se conserva en [la evidencia del Analista 2](reports/analista2/RESULTADOS.md).

La [evaluación externa exploratoria](reports/external_validation/INFORME.md) se realizó aparte con 42 fotografías de Wikimedia Commons. En las 36 de categorías conocidas, ResNet-50 obtuvo **38,89 % de exactitud y 33,66 % de F1 macro**. En las otras seis, el aviso al 60 % se activó cuatro veces. Los resultados externos no forman parte del experimento oficial de TrashNet.

En la [segunda evaluación externa](reports/external_validation_v2/INFORME.md), con 60 fotos de residuos individuales y diez por clase, MobileNetV3-Large obtuvo **53,33 %**, EfficientNet-B0 **61,67 %** y ResNet-50 **43,33 %** de exactitud. Las tres arquitecturas acertaron más casos de fondo sencillo que cotidiano. Ninguna acertó los diez ejemplos evaluados de basura residual. Esta comparación describe las muestras y mantiene la selección original de ResNet-50.

En V2, las tres arquitecturas mejoraron en las dos muestras de diagnóstico. La comparación reservada cambió a la vez la arquitectura y el protocolo de aumentos. El contraste por arquitectura se apoya en las dos muestras ya conocidas. La prueba original de TrashNet se evaluó únicamente con V1 y se conserva como referencia histórica. [Protocolo y comandos](reports/generalizacion_v2/PROTOCOLO.md)

## Entrenar y evaluar en Colab

1. Abre el [notebook de entrenamiento en Colab](https://colab.research.google.com/github/RubenFC1/TrashNet-Computer-Vision/blob/integracion/proyecto-final/notebooks/Entrenamiento_TrashNet_Colab.ipynb).
2. En **Entorno de ejecución → Cambiar tipo de entorno de ejecución**, selecciona **GPU T4**. Usa **Ejecutar todas** y autoriza el acceso de Colab a Drive.
3. Descarga **Mi unidad → TrashNet_AI → proyecto_final_v1 → TrashNet_resultados_Colab.zip**. Los estados de reanudación están en `proyecto_final_v1/runs/`. Deja espacio para los tres optimizadores, mejores épocas y el ZIP.

Si se interrumpe Colab, vuelve a ejecutar todas las celdas con la misma carpeta de Drive. Se recuperan las épocas completas y las corridas que ya finalizaron se omiten. `revision_git.txt` fija el código de esa carpeta de resultados. Para repetir un experimento con otra revisión, usa una carpeta de Drive diferente. Ejecuta una sola sesión a la vez en la misma carpeta.

La auditoría de datos verifica hashes y cobertura de las particiones originales sin generar informes nuevos. El entrenamiento usa el disco de Colab para las imágenes y guarda al término de cada época en Drive. Las tres arquitecturas ajustan todas las capas desde el inicio con los mismos criterios, AMP FP16 y GradScaler en entrenamiento, FP32 en validación y prueba, y dos workers. La semilla y el estado de los generadores facilitan reproducir el procedimiento, con posibles diferencias entre GPU o versiones. Se conservan AdamW con `weight_decay=0.01`, recorte con razón 3:4 a 4:3, ausencia de scheduler y mejora estricta para early stopping.

## Aplicación local en Windows

Si ya se importó el ZIP V2 en esta copia del proyecto, ejecuta `.\Iniciar_TrashNet.cmd` y abre la aplicación. Una copia nueva necesita el ZIP V2 para activar el modelo definitivo. [TrashNet AI local](http://127.0.0.1:8501)

Ejecuta estos comandos una sola vez desde la raíz del proyecto. Se recomienda Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
```

Si guardaste el ZIP junto a la carpeta del repositorio, impórtalo desde la raíz del proyecto. Ajusta la ruta si está en otra carpeta.

```powershell
.\.venv\Scripts\python.exe importar_resultados_colab.py "..\TrashNet_generalizacion_v2.zip"
.\Iniciar_TrashNet.cmd
```

El importador comprueba los tres modelos, el protocolo, la selección y los hashes. Guarda V2 en `entrega/resultados_v2/<hash>/` y conserva V1 en `entrega/resultados/<hash>/`. Si necesitas instalar el respaldo y tienes el ZIP original, ejecuta `.\.venv\Scripts\python.exe importar_resultados_colab.py "..\TrashNet_resultados_Colab.zip"`. Streamlit abre con V2 cuando está instalado, y el selector permite usar ResNet-50 V1 durante la sesión.

Carga un JPG, JPEG o PNG de un solo residuo centrado, visible, bien iluminado y con fondo sencillo. El aviso se activa por debajo del **60 %**. Una probabilidad alta de Softmax puede acompañar una predicción incorrecta, en especial con basura residual, escenas complejas y objetos fuera de las seis clases. La orientación de separación depende de las reglas locales de reciclaje.

Tras importar, prueba la inferencia real con una foto propia y luego prueba la misma imagen en la aplicación.

```powershell
.\.venv\Scripts\python.exe validar_entrega.py "C:\ruta\a\residuo.jpg" --version V2
```

Para ejecutar la validación local con imágenes originales y pruebas sintéticas, primero descarga TrashNet si falta. Las pruebas usan pesos sin entrenar, un modelo pequeño para la reanudación y archivos temporales para la exportación e importación.

```powershell
.\.venv\Scripts\python.exe descargar_datos_analista2.py
.\.venv\Scripts\python.exe -m unittest -v test_analista2 test_proyecto_final test_generalizacion_v2
```

Consulta la [explicación del sistema](EXPLICACION_PROYECTO.md), el [Diario de Trabajo Reflexivo](docs/prompts/validacion_final.md), la [comprobación real de V2 en CPU](reports/generalizacion_v2/validacion_cpu_app.csv) y la [documentación original del Analista 2](README_ANALISTA2.md). Los reportes históricos mantienen sus instrucciones originales de publicación y de reanudación CPU.

## Preparación original de TrashNet

El flujo final reutiliza estos artefactos versionados. Los comandos de la sección siguiente reproducen el análisis inicial y regeneran los artefactos, por lo que se reservan para reproducir ese objetivo en un entorno independiente.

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

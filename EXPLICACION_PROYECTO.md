# Cómo funciona TrashNet AI

TrashNet AI clasifica una foto de un residuo como cartón, vidrio, metal, papel, plástico o basura residual. Busca apoyar la separación en origen y se relaciona con la meta 11.6 del ODS 11, sobre impacto ambiental urbano, y la meta 12.5 del ODS 12, sobre reducción, reciclaje y reutilización de residuos. La aportación del equipo es un prototipo de clasificación académica. [ODS 11](https://sdgs.un.org/goals/goal11) · [ODS 12](https://sdgs.un.org/goals/goal12)

## Datos

TrashNet aporta 2 527 fotografías de 512 × 384. El equipo verificó su decodificación y buscó duplicados. Encontró tres pares idénticos con etiquetas contradictorias y excluyó los seis archivos. Las 2 521 fotografías restantes se repartieron por clase con semilla 42. Hay 1 765 para entrenamiento, 378 para validación y 378 para prueba. El protocolo y el orden de clases están en `config.json`. La auditoría actual compara las rutas y el contenido con el ZIP oficial y comprueba que los CSV coincidan con las versiones originales.

## Redes y transferencia de aprendizaje

Una red neuronal convolucional aprende filtros que responden a patrones visuales. En las primeras capas suelen aparecer bordes y texturas. Las capas posteriores combinan esas señales para representar formas y estructuras. Con transferencia de aprendizaje se parte de pesos entrenados en ImageNet, se reemplaza la salida original por seis logits y se ajusta toda la red a TrashNet.

| Red | Idea principal |
| --- | --- |
| MobileNetV3-Large | Usa bloques eficientes con cuellos de botella invertidos y atención a canales. Su diseño busca reducir el costo de inferencia. |
| EfficientNet-B0 | Usa bloques eficientes derivados de convoluciones separables y sirve como arquitectura base de una familia que escala profundidad, anchura y resolución. |
| ResNet-50 | Usa conexiones residuales que suman una ruta corta a las transformaciones de los bloques. Estas conexiones facilitan el flujo de gradientes en una red profunda. |

## Entrenamiento, selección y evaluación

Las tres redes reciben imágenes RGB de 224 × 224. Los aumentos aleatorios solo se usan al entrenar. Durante validación, prueba e inferencia se aplican las transformaciones deterministas de los pesos de cada red. AdamW actualiza los pesos con tasa de aprendizaje de 0.0001. La pérdida CrossEntropyLoss pondera cada clase con el inverso de su frecuencia relativa en entrenamiento, de forma que las clases menos frecuentes pesen más. GPU usa AMP FP16 con escalador para entrenar y FP32 para evaluar.

Se guardan el mejor estado según F1 macro de validación y el estado completo para reanudar. El límite es de diez épocas y se detiene tras tres sin mejora. Se elige una arquitectura por el mayor F1 macro de validación. Ante empate exacto, se toma la primera del orden MobileNetV3-Large, EfficientNet-B0 y ResNet-50. En V1 se evaluaron en la prueba original de TrashNet los tres modelos ya fijados. V2 mantuvo las particiones y añadió variaciones moderadas de iluminación, color, geometría, desenfoque y oclusión parcial durante entrenamiento. La comparación de V2 usó validación y fotografías externas.

- **Accuracy o exactitud** es la proporción de aciertos totales.
- **Precisión** mide qué fracción de las predicciones de una clase es correcta.
- **Recall o sensibilidad** mide qué fracción de los ejemplos reales de una clase se recupera.
- **F1** es la media armónica de precisión y recall. Su versión macro promedia las seis clases con igual peso.
- **Matriz de confusión** muestra las clases reales por fila y las predichas por columna. Normalizar por fila permite ver la proporción de cada error dentro de su clase real.

El ZIP incluye predicciones y ejemplos visuales para investigar los errores. El conteo de confusiones indica qué pares conviene revisar. Distinguir causas como reflejos, etiquetas impresas o recortes requiere examinar las imágenes, por lo que el reporte automático conserva las evidencias y no atribuye causas sin revisión.

## V1 y la prueba histórica de TrashNet

Las tres redes completaron diez épocas en una NVIDIA Tesla T4 de Google Colab. **ResNet-50** se seleccionó con los pesos de su séptima época, que alcanzaron **93,39 % de exactitud y 92,22 % de F1 macro en validación**. En prueba obtuvo **92,59 % de exactitud, 91,79 % de F1 macro y 350 aciertos de 378**. EfficientNet-B0 acertó la misma cantidad en prueba y obtuvo un F1 macro de 91,01 %. Esto muestra por qué conviene observar la exactitud y el F1 macro juntos en un conjunto desbalanceado.

El error más frecuente de ResNet-50 fue predecir papel en seis imágenes de cartón. La matriz indica la frecuencia del error, y las imágenes permiten examinar los casos individualmente. La comprobación local en CPU usó un ejemplo correcto por clase y un ejemplo de baja probabilidad elegidos de la prueba ya evaluada. Esa comprobación sirve para verificar el funcionamiento de la aplicación y la concordancia con Colab. [Comparativa](reports/final/comparison.csv) · [Matriz de confusión](reports/final/resnet50/test_matrix_absoluta.png) · [Inferencias de comprobación](reports/final/validacion_cpu.csv)

## V2 y las tres muestras externas

En la primera evaluación, ResNet-50 V1 acertó 14 de 36 fotos de clases conocidas. En dos de seis entradas fuera de alcance asignó más del 97 % a una clase. La segunda evaluación usó 60 fotos de residuos individuales. Con V1, EfficientNet-B0 obtuvo la mayor exactitud, 61,67 %, y ninguna red acertó un caso de basura residual. Las tres arquitecturas V2 mejoraron en ambas muestras de diagnóstico. [Primera evaluación](reports/external_validation/INFORME.md) · [Segunda evaluación](reports/external_validation_v2/INFORME.md) · [Comparaciones V1–V2](reports/generalizacion_v2/RESULTADOS.md)

**MobileNetV3-Large V2** quedó fijado en la época 8 de 10 por el mayor F1 macro de validación de V2, **92,37 %**, con **92,33 % de exactitud**. En las 60 fotos reservadas, obtuvo **56,67 % de exactitud y 52,31 % de F1 macro** con 34 aciertos. ResNet-50 V1, como referencia fija, obtuvo **45,00 % de exactitud y 41,40 % de F1 macro** con 27 aciertos. Ambos fallaron los diez casos de basura residual. Como cambiaron la arquitectura y el protocolo, esta comparación por sí sola combina los efectos de ambos cambios. La muestra documenta un resultado exploratorio en estas fotos. MobileNetV3-Large V2 es el modelo definitivo de la aplicación y ResNet-50 V1 es el respaldo. [Resultados y matrices](reports/generalizacion_v2/RESULTADOS.md)

## Flujo y archivos

| Archivo | Responsabilidad |
| --- | --- |
| `descargar_datos_analista2.py` y `verificar_trashnet.py` | Descarga oficial y comprobación de datos y particiones. |
| `entrenar_analista2.py` | Entrena las tres redes y guarda checkpoints, curvas, historial y métricas de validación. |
| `evaluar_trashnet.py` | Fija el modelo seleccionado, calcula métricas de prueba, genera evidencias y empaqueta la entrega. |
| `inferencia.py` | Carga el modelo con el orden de clases original y aplica el mismo preprocesamiento que en evaluación. |
| `importar_resultados_colab.py` | Comprueba cada ZIP con su protocolo, guarda V1 y V2 en rutas separadas y activa la entrega de esa versión. |
| `app.py` | Procesa la foto en CPU, muestra las seis probabilidades y las evidencias, y ofrece una orientación de separación. |
| `validar_entrega.py` | Verifica la inferencia del modelo real importado sobre una foto proporcionada. |

Fotografía un solo residuo, céntralo y usa buena iluminación y un fondo sencillo. Las probabilidades de Softmax son estimaciones sin calibrar. La aplicación avisa cuando la estimación máxima es menor al 60 %. Una probabilidad alta puede acompañar una clasificación incorrecta y una predicción de material no garantiza su aceptación para reciclaje. El sistema siempre propone una de sus seis clases y puede fallar con basura residual, escenas complejas u objetos fuera de alcance.

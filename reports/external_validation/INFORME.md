# Evaluación externa exploratoria de TrashNet AI

ResNet-50 acertó **14 de 36** fotos externas de categorías conocidas (**38,89 % de exactitud, 33,66 % de F1 macro**). En la prueba oficial de TrashNet obtuvo **92,59 % de exactitud y 91,79 % de F1 macro**. Esos resultados corresponden a conjuntos distintos. La diferencia evidencia una pérdida de desempeño en estas fotos, sin estimar cuánto caería en otros escenarios. ResNet-50 sigue siendo el modelo seleccionado por validación de TrashNet.

## Método

Se fijaron antes de inferir 42 fotografías reales de Wikimedia Commons. Las 36 de clases conocidas tienen seis imágenes por clase y dos por cada nivel de dificultad. Se anotaron las condiciones visibles antes de predecir. Para baja se buscó un sujeto aislado y fondo sencillo. Para media, variaciones de ángulo, iluminación o entorno. Para alta, oclusión, suciedad, deformación o escenas complejas. Los seis casos restantes incluyen dos orgánicos, dos mezclas de residuos y dos objetos en uso o exhibición.

Se utilizaron las versiones reducidas de Commons, generalmente de 330 píxeles de ancho, con el preprocesamiento de evaluación de cada arquitectura. La [ficha de fuentes](fuentes.csv) registra la página, el archivo original, la versión evaluada, autor, licencia, notas previas y SHA-256. El [registro de ejecución](ejecucion.json) conserva la huella del manifiesto fijado. El [cotejo de duplicados](cotejo_duplicados.csv) no detectó coincidencias entre las 42 ni frente a los 2 527 archivos de TrashNet. Se usó SHA-256 y el criterio visual original del proyecto, con diferencia de Hamming de hasta 8 bits en dHash de 128 bits y diferencia RGB media de hasta 4 en miniaturas de 32 × 32. El cotejo puede omitir copias transformadas.

Los tres checkpoints se verificaron contra los hashes del ZIP de Colab. Se ejecutaron 126 inferencias en CPU con cuatro hilos y el umbral original del 60 %. El tiempo por imagen cubre transformación, propagación y Softmax. Excluye decodificación y calentamiento y depende del equipo.

## Clases conocidas

| Modelo | Aciertos externos | Exactitud externa | F1 macro externo | Exactitud TrashNet | F1 macro TrashNet |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV3-Large | 12/36 | 33,33 % | 27,09 % | 91,53 % | 90,74 % |
| EfficientNet-B0 | 14/36 | 38,89 % | 35,26 % | 92,59 % | 91,01 % |
| ResNet-50 | 14/36 | 38,89 % | 33,66 % | 92,59 % | 91,79 % |

| Modelo | Baja | Media | Alta |
| --- | ---: | ---: | ---: |
| MobileNetV3-Large | 3/12 | 4/12 | 5/12 |
| EfficientNet-B0 | 5/12 | 6/12 | 3/12 |
| ResNet-50 | 5/12 | 5/12 | 4/12 |

Los niveles tienen 12 fotografías cada uno. MobileNetV3-Large acertó más casos etiquetados como difíciles que fáciles. La dificultad es una calificación visual de esta muestra y no mostró un patrón uniforme entre las arquitecturas. Las medianas de inferencia fueron 90,7 ms, 268,1 ms y 505,4 ms, respectivamente. [Comparativa](comparativa.csv) · [Gráfica comparativa](comparativa.png) · [Gráfica por dificultad](por_dificultad.png) · [Precisión, recall y F1 por clase](por_categoria.csv) · [Predicciones completas](predicciones.csv)

### Posibles causas visuales

- **Basura residual.** Las tres redes fallaron los seis casos para esta clase. ResNet-50 etiquetó cuatro como papel y dos como metal. La forma plana y los pliegues de una mascarilla, o la textura fina de un envoltorio, pueden parecerse a una hoja. La clase residual agrupa objetos con poca semejanza entre sí. [Mascarilla clasificada como papel](evidencias/trash_01.jpg)
- **Vidrio.** ResNet-50 acertó uno de seis. En `glass_06`, la botella compite con un suelo oscuro y fragmentos pequeños. En `glass_05`, los reflejos del vidrio aparecen entre el césped. Esas señales podrían dificultar identificar el material a partir de la forma. [Botella y fragmentos clasificados como papel](evidencias/glass_06.jpg)
- **Metal, plástico y cartón.** En `metal_03` se ve una lata en picado sobre una superficie beige. En `plastic_06` un fardo de botellas aplastadas ocupa todo el plano y se pierden las siluetas individuales. En `cardboard_05`, el cartón compactado muestra capas de material sin la forma típica de una caja. Estas son hipótesis a partir de lo visible, no atribuciones causales al modelo. [Lata](evidencias/metal_03.jpg) · [Fardo PET](evidencias/plastic_06.jpg) · [Cartón compactado](evidencias/cardboard_05.jpg)

ResNet-50 acertó 4/6 de cartón, 1/6 de vidrio, 2/6 de metal, 5/6 de papel y 2/6 de plástico. Dieciocho de sus 22 errores de clase conocida quedaron sin aviso. [Matriz MobileNetV3-Large](confusion_mobilenet_v3_large.png) · [Matriz EfficientNet-B0](confusion_efficientnet_b0.png) · [Matriz ResNet-50](confusion_resnet50.png) · [Galería con atribuciones](evidencias.md)

## Fuera del alcance

Los seis casos se excluyeron de la exactitud y el F1 macro. Todas las redes asignaron una de sus seis etiquetas porque su salida es de clasificación cerrada.

| Modelo | Aviso con umbral del 60 % | Probabilidad máxima de al menos 90 % |
| --- | ---: | ---: |
| MobileNetV3-Large | 1 de 6 | 3 de 6 |
| EfficientNet-B0 | 2 de 6 | 2 de 6 |
| ResNet-50 | 4 de 6 | 2 de 6 |

ResNet-50 asignó el corazón de manzana a basura residual con **99,04 %** y la guitarra a cartón con **97,39 %**. Ninguno activó el aviso. El 90 % de la tabla es descriptivo. El umbral de la aplicación siguió en 60 %. En estas fotos, el aviso señaló algunos casos pero dejó pasar predicciones con Softmax alto sobre objetos ajenos a la tarea. [Predicciones fuera de alcance](fuera_de_alcance.csv) · [Fotografías atribuidas](evidencias.md#fuera-de-alcance)

## Alcance y reproducción

La muestra es pequeña, equilibrada deliberadamente y seleccionada por conveniencia. La dificultad es subjetiva. Las fotos difieren de TrashNet en formato, encuadre, fondo, fuente y tipo de objeto. Algunas escenas tienen varios objetos del mismo material dominante. Las etiquetas describen el material o tipo objetivo de la escena y no certifican su reciclabilidad. La diferencia de F1 macro entre modelos en esta muestra no justifica cambiar la selección.

Desde la raíz del proyecto, con la entrega Colab importada y el dataset oficial disponible para el cotejo, ejecuta `./.venv/Scripts/python.exe evaluar_externas.py --descargar`. Las fotografías se descargan en `external_photos/` y se verifican contra el manifiesto. GitHub conserva las evidencias visuales seleccionadas con atribución. Una nueva ejecución puede producir tiempos distintos.

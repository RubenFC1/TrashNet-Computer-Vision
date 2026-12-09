# Segunda evaluación externa · Residuos individuales

Los tres modelos mejoraron en la segunda muestra externa. **EfficientNet-B0 obtuvo 61,67 % de exactitud**, MobileNetV3-Large 53,33 % y ResNet-50 43,33 %. La prueba oficial de TrashNet sigue entre 91,53 % y 92,59 %. Las tres redes acertaron más fotografías de fondo sencillo que de fondo cotidiano en esta segunda muestra.

## Método

Antes de buscar se revisaron los ejemplos de las seis clases de TrashNet y una cuadrícula de 28 imágenes de su clase `trash`. Para esta clase se buscaron envoltorios flexibles y envases desechables, como tubos y cápsulas. Para las demás se buscaron cajas y cartón corrugado, botellas de vidrio, latas metálicas, sobres y bolsas de papel, y envases de plástico rígido.

Se eligieron 60 fotografías de Wikimedia Commons, con diez por clase. Cinco de cada clase se asignaron a fondo sencillo y cinco a fondo cotidiano. Se buscó un objeto principal visible, iluminación suficiente, encuadre cercano y pocas distracciones. Algunas imágenes de archivo muestran envases representativos cuyo estado de descarte no puede verificarse. Se preservó el encuadre publicado y se usaron versiones de Commons con al menos 512 píxeles en el lado menor. El [manifiesto fijado antes de inferir](fuentes.csv) registra atribución, licencia, archivo original, versión analizada, grupo, nota visual y SHA-256.

El [cotejo](cotejo_duplicados.csv) se hizo entre las 60 fotos y contra los 2 527 archivos de TrashNet y las 42 fotos de la primera evaluación externa. Se usó SHA-256 y el criterio visual del proyecto, con dHash de 128 bits a distancia de Hamming de hasta 8 y diferencia media RGB de hasta 4 sobre miniaturas de 32 × 32. El cotejo visual incluye el reflejo horizontal. Esta prueba puede omitir duplicados con recortes u otras transformaciones importantes.

Se usaron los tres checkpoints finales y sus preprocesamientos en CPU, con el aviso original del 60 %. Se calcularon las métricas macro sobre las seis clases. En la comparación, la primera evaluación externa conserva solo sus 36 fotos de clases conocidas. El corte del 90 % del análisis de errores sirve para describir predicciones de probabilidad alta.

## Comparación de los tres experimentos

Cada celda muestra exactitud y F1 macro, en ese orden.

| Arquitectura | TrashNet prueba · 378 | Externa 1 · 36 | Externa 2 · 60 |
| --- | ---: | ---: | ---: |
| MobileNetV3-Large | 91,53 % / 90,74 % | 33,33 % / 27,09 % | 53,33 % / 48,95 % |
| EfficientNet-B0 | 92,59 % / 91,01 % | 38,89 % / 35,26 % | 61,67 % / 58,21 % |
| ResNet-50 | 92,59 % / 91,79 % | 38,89 % / 33,66 % | 43,33 % / 38,66 % |

| Arquitectura | Externa 2 · aciertos | Precisión macro | Recall macro | Fondo sencillo | Fondo cotidiano |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV3-Large | 32/60 | 52,82 % | 53,33 % | 20/30 · 66,67 % | 12/30 · 40,00 % |
| EfficientNet-B0 | 37/60 | 57,29 % | 61,67 % | 21/30 · 70,00 % | 16/30 · 53,33 % |
| ResNet-50 | 26/60 | 47,11 % | 43,33 % | 17/30 · 56,67 % | 9/30 · 30,00 % |

La exactitud subió **20,00**, **22,78** y **4,44 puntos porcentuales**, respectivamente, frente a la primera muestra externa. La tabla por fondo contiene las cuatro métricas de cada grupo. En la segunda muestra, el recall macro coincide con la exactitud porque las clases tienen el mismo número de ejemplos. [Comparativa completa](comparativa.csv) · [Gráfica de las cuatro métricas](comparativa.png) · [Métricas por fondo](por_fondo.csv) · [Métricas por clase](por_categoria.csv)

## Errores y señales visuales

| Clase | MobileNetV3-Large | EfficientNet-B0 | ResNet-50 |
| --- | ---: | ---: | ---: |
| Cartón | 9/10 | 8/10 | 5/10 |
| Vidrio | 7/10 | 9/10 | 5/10 |
| Metal | 7/10 | 7/10 | 6/10 |
| Papel | 5/10 | 5/10 | 8/10 |
| Plástico | 4/10 | 8/10 | 2/10 |
| Basura residual | 0/10 | 0/10 | 0/10 |

- **Basura residual** siguió siendo la clase más difícil. MobileNetV3-Large, EfficientNet-B0 y ResNet-50 la confundieron con metal en cuatro, seis y cinco casos, respectivamente. En una cápsula de café cuyo sello metálico domina la foto, ResNet-50 predijo metal con **99,98 %**. El brillo del sello es una posible explicación visual de la confusión entre el componente y el residuo completo. [Cápsula y atribución](evidencias.md#trash_sencillo_03--trash--fondo-sencillo)
- **Papel y cartón** se confundieron con frecuencia. Una tarjeta manuscrita de papel se clasificó como cartón por las tres redes. Su forma rectangular y el pliegue central son rasgos compartidos con algunos envases de cartón. [Tarjeta y atribución](evidencias.md#paper_cotidiano_03--paper--fondo-cotidiano)
- **Materiales de envases.** ResNet-50 acertó 2/10 fotos de plástico frente a 8/10 de EfficientNet-B0. También etiquetó una botella oscura de vidrio como metal con **99,30 %**. Se observan una tapa metálica, una etiqueta grande y poca transparencia en esa toma. Esas señales son hipótesis, pues el experimento no aisló los rasgos que usó el modelo. [Botella y atribución](evidencias.md#glass_cotidiano_03--glass--fondo-cotidiano)

Con probabilidades máximas de al menos 90 % hubo **9 errores de MobileNetV3-Large**, **5 de EfficientNet-B0** y **11 de ResNet-50**. Esos errores quedaron sin aviso con el umbral del 60 %. La probabilidad Softmax no equivale a certeza sobre el material. [Errores de alta probabilidad](errores_alta_probabilidad.csv) · [Predicciones con las seis probabilidades](predicciones.csv) · [Galería con atribuciones](evidencias.md)

[Matriz MobileNetV3-Large](confusion_mobilenet_v3_large.png) · [Matriz EfficientNet-B0](confusion_efficientnet_b0.png) · [Matriz ResNet-50](confusion_resnet50.png)

## Interpretación y reproducción

En estas muestras, las redes rindieron mejor con residuos individuales y también con fondos sencillos dentro de la segunda evaluación. Los grupos contienen objetos distintos, no pares del mismo objeto fotografiado con dos fondos. Además del fondo cambiaron el encuadre, la resolución, los tipos de envase y la presencia de objetos en la escena. Por eso el diseño no permite estimar un efecto causal del fondo. La muestra es pequeña y fue seleccionada por conveniencia. **ResNet-50 sigue activo**, de acuerdo con el criterio de validación original de TrashNet.

Con la entrega de Colab importada y TrashNet disponible, ejecuta `./.venv/Scripts/python.exe evaluar_externas_v2.py --descargar` desde la raíz. Las fotos se guardan en `external_photos_v2/`. El programa recupera también las versiones evaluadas en la primera muestra si faltan para cotejarlas. Git conserva los reportes y los ejemplos redistribuibles con su atribución. [Registro de ejecución](ejecucion.json)

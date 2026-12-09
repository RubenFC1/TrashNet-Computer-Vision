# Generalización V2 · Resultados

**MobileNetV3-Large V2 acertó 34 de 60 fotos reservadas (56,67 %), frente a 27 de 60 (45,00 %) de ResNet-50 V1.** Su F1 macro fue 52,31 %, frente a 41,40 %. Ninguno acertó los diez casos de basura residual.

## Modelos y protocolo

Se verificó la estructura y los hashes del ZIP de Colab, y se cargaron los tres checkpoints V2 en CPU con su preprocesamiento correspondiente. El paquete de validación confirmó a MobileNetV3-Large V2 como el candidato, en la época 8. Se registraron los SHA-256 de este checkpoint y del ResNet-50 V1 original, junto con el hash del manifiesto de las 60 fotos, antes de inferir en la reserva. El umbral de aviso fue 60 %. [Registro de los dos modelos fijados](resultados/reservada/candidato_fijado.json) · [Integridad del ZIP](resultados/validacion_colab/integridad.json)

| Arquitectura V2 | Mejor época | Exactitud en validación | F1 macro en validación |
| --- | ---: | ---: | ---: |
| MobileNetV3-Large | 8 | 92,33 % | 92,37 % |
| EfficientNet-B0 | 10 | 91,80 % | 90,78 % |
| ResNet-50 | 7 | 91,53 % | 89,65 % |

El test oficial de TrashNet ya se evaluó en V1 y queda como referencia histórica. Las muestras externas 1 y 2 se usan para diagnóstico. [Validación de Colab](resultados/validacion_colab/comparativa.csv)

## Diagnóstico sobre las dos muestras conocidas

| Muestra | Arquitectura | Exactitud V1 → V2 | F1 macro V1 → V2 | Errores con probabilidad ≥90 % V1 → V2 |
| --- | --- | ---: | ---: | ---: |
| Externa 1 · 36 | MobileNetV3-Large | 33,33 % → 36,11 % | 27,09 % → 32,90 % | 3 → 3 |
| Externa 1 · 36 | EfficientNet-B0 | 38,89 % → 47,22 % | 35,26 % → 42,02 % | 3 → 3 |
| Externa 1 · 36 | ResNet-50 | 38,89 % → 41,67 % | 33,66 % → 38,72 % | 8 → 10 |
| Externa 2 · 60 | MobileNetV3-Large | 53,33 % → 56,67 % | 48,95 % → 52,18 % | 9 → 7 |
| Externa 2 · 60 | EfficientNet-B0 | 61,67 % → 66,67 % | 58,21 % → 60,73 % | 5 → 5 |
| Externa 2 · 60 | ResNet-50 | 43,33 % → 55,00 % | 38,66 % → 49,48 % | 11 → 15 |

- **Por fondo.** En la externa 2, con 30 fotos por grupo, la exactitud sobre fondo cotidiano subió de 40,00 % a 46,67 % para MobileNetV3-Large, de 53,33 % a 60,00 % para EfficientNet-B0 y de 30,00 % a 50,00 % para ResNet-50. En fondo sencillo, los cambios fueron 66,67 % → 66,67 %, 70,00 % → 73,33 % y 56,67 % → 60,00 %. La externa 1 usa una anotación retrospectiva del fondo y tiene grupos desiguales. [Desglose por fondo](resultados/diagnostico/por_fondo.csv)
- **Por categoría.** En la externa 2, MobileNetV3-Large pasó de 4/10 a 6/10 en plástico. ResNet-50 pasó de 5/10 a 9/10 en cartón y de 8/10 a 6/10 en papel. EfficientNet-B0 pasó de 8/10 a 10/10 en cartón y de 8/10 a 7/10 en plástico. [Desglose por categoría](resultados/diagnostico/por_categoria.csv)
- **Basura residual.** Solo MobileNetV3-Large V2 acertó un caso en la externa 1 (1/6, frente a 0/6 en V1). Las seis combinaciones de versión y arquitectura obtuvieron 0/10 en la externa 2. Las mejoras globales no se trasladaron de forma consistente a esta clase.

La mayor exactitud del diagnóstico y la menor frecuencia de errores de alta probabilidad son aspectos distintos. ResNet-50 V2 mejoró el acierto total y acumuló más errores con probabilidad de al menos 90 % en ambas muestras. Este corte del 90 % es descriptivo. El aviso siguió fijado en 60 %. [Gráfica de diagnóstico](resultados/diagnostico/comparativa.png) · [Errores de alta probabilidad](resultados/diagnostico/errores_alta_probabilidad.csv) · [Predicciones y matrices](resultados/diagnostico/)

## Comparación directa en la muestra reservada

| Modelo fijado | Aciertos | Exactitud | F1 macro | Fondo sencillo | Fondo cotidiano | Errores ≥90 % | Errores sin aviso |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 V1 | 27/60 | 45,00 % | 41,40 % | 13/30 | 14/30 | 11 | 26 |
| MobileNetV3-Large V2 | 34/60 | 56,67 % | 52,31 % | 19/30 | 15/30 | 4 | 18 |

El candidato ganó **7 aciertos netos**, **11,67 puntos de exactitud** y **10,91 puntos de F1 macro**. Aciertó 11 fotos que la referencia falló y falló 4 que la referencia acertó. En 23 acertaron ambos y en 22 fallaron ambos.

| Categoría | ResNet-50 V1 | MobileNetV3-Large V2 |
| --- | ---: | ---: |
| Cartón | 6/10 | 7/10 |
| Vidrio | 2/10 | 5/10 |
| Metal | 6/10 | 7/10 |
| Papel | 6/10 | 6/10 |
| Plástico | 7/10 | 9/10 |
| Basura residual | 0/10 | 0/10 |

En basura residual, MobileNetV3-Large V2 predijo seis casos como cartón y cuatro como metal. ResNet-50 V1 predijo seis como papel, dos como cartón, uno como metal y uno como plástico. Ambos avisaron en solo tres de los diez errores de esa clase. Por ejemplo, MobileNetV3-Large V2 asignó **96,65 %** a cartón para `trash_cotidiano_02`, una foto de guantes desechados. La probabilidad alta no verifica el material. [Fuentes de las fotos](reservada/fuentes.csv) · [Predicciones emparejadas](resultados/reservada/pares.csv) · [Gráfica y matrices](resultados/reservada/)

## Interpretación

La exactitud y el F1 macro mejoraron en las seis comparaciones de la misma arquitectura sobre los conjuntos de diagnóstico. La reserva favoreció al candidato frente a la referencia fijada. Como esa comparación cambia **arquitectura y protocolo** a la vez, no permite aislar cuánto de la diferencia se debe al aumento de datos. La muestra es pequeña y de conveniencia, y el fallo en basura residual persiste. Estos resultados tampoco cambian el modelo activo de la aplicación.

# Resultados preliminares del Analista 2

Avance del 4 de diciembre de 2026. Ejecución local iniciada el 3 de diciembre en Ciudad de México.

| Aspecto | Resultado |
| --- | --- |
| EfficientNet-B0 | Una época real completada |
| Entrenamiento | 1 765 imágenes, batch 32, 56 lotes |
| Validación | 378 imágenes |
| Accuracy de validación | 0.695767 (69.58%) |
| F1 macro de validación | 0.666952 |
| Aciertos | 263 de 378 |
| Tiempo de entrenamiento más validación | 7.58 minutos |
| Mejor época | 1 (única época ejecutada) |
| ResNet-50 | Implementado y probado; entrenamiento sobre TrashNet pendiente |
| Pruebas automatizadas | 8 aprobadas |
| Conjunto de prueba | No utilizado |

Las métricas provienen de `efficientnet_b0_inicial/validation_best.json` y las predicciones se incluyen en el mismo directorio. No se calculó desempeño de prueba. El modelo todavía no permite comparar conclusivamente las arquitecturas ni afirmar generalización fuera de TrashNet.

## Métricas por clase

| Clase | Precisión | Recall | F1 | Soporte |
| --- | ---: | ---: | ---: | ---: |
| cardboard | 0.7941 | 0.8852 | 0.8372 | 61 |
| glass | 0.7333 | 0.5867 | 0.6519 | 75 |
| metal | 0.6406 | 0.6721 | 0.6560 | 61 |
| paper | 0.7604 | 0.8202 | 0.7892 | 89 |
| plastic | 0.7037 | 0.5278 | 0.6032 | 72 |
| trash | 0.3611 | 0.6500 | 0.4643 | 20 |

## Interpretación y pendientes

El mayor F1 de esta corrida corresponde a `cardboard` (0.8372) y el menor a `trash` (0.4643). Esto describe una única época y una única partición; no establece una conclusión sobre el modelo final.

Continuar EfficientNet con `Continuar_EfficientNet.cmd` una vez terminada esta corrida. Confirmar con el Analista 1 que también ajuste todas las capas y use los mismos valores restantes de AdamW. Después entrenar ResNet-50 bajo el mismo presupuesto y reservar test hasta terminar la selección.

El cambio a TrashNet y la cobertura de los entregables clásicos de la actividad siguen sujetos a la confirmación que el equipo asignó al portavoz.

El código y las evidencias están en la rama local `modelo/efficientnet-resnet`; no se han publicado en GitHub. El cuaderno de Colab fue revisado sintácticamente, pero no se ejecutó en Colab.

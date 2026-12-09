# Experimento de generalización v2

Los resultados originales, la entrega activa de ResNet-50 y las dos evaluaciones externas se conservan. Este experimento pregunta si un aumento de datos más variado mejora el desempeño sobre fotos externas. La corrida de Colab y la evaluación externa están completas. [Resultados V2](RESULTADOS.md)

## Diferencia respecto del entrenamiento original

Se conservan TrashNet, las particiones, las seis clases, las tres arquitecturas y los pesos iniciales ImageNet-1K V1. Se mantienen el ajuste fino de todas las capas, entrada 224 × 224, lote 32, semilla 42, AdamW con tasa 0,0001, pérdida ponderada con conteos de entrenamiento, máximo de 10 épocas, paciencia 3 y AMP FP16 en GPU. La selección del mejor checkpoint de cada red y del candidato entre las tres usa exclusivamente F1 macro de validación.

El recorte aleatorio y el volteo horizontal originales se mantienen. Solo en entrenamiento se añaden estas operaciones.

| Operación | Probabilidad | Intensidad |
| --- | ---: | --- |
| Brillo, contraste y saturación | 70 % | Brillo y contraste ±15 %. Saturación ±12 %. |
| Rotación o perspectiva | 50 % | Se elige una de las dos. Rotación hasta ±10° o perspectiva con escala 0,15. |
| Desenfoque gaussiano | 15 % | Núcleo 3 × 3 y sigma de 0,1 a 1,0. |
| Oclusión rectangular | 25 % | Cubre entre 2 % y 8 % de la imagen. El relleno usa la media RGB de ImageNet. |

La geometría usa relleno gris y la interpolación del modelo. Validación e inferencia siguen usando la transformación determinista original de cada arquitectura. [Configuración v2](../../config_generalizacion_v2.json)

## Cómo ejecutar

1. Abre [Generalización TrashNet en Google Colab](https://colab.research.google.com/github/RubenFC1/TrashNet-Computer-Vision/blob/experimento/generalizacion-v2/notebooks/Generalizacion_TrashNet_Colab.ipynb).
2. Selecciona **GPU T4** en **Entorno de ejecución → Cambiar tipo de entorno de ejecución**, pulsa **Ejecutar todas** y autoriza Google Drive.
3. Descarga `MyDrive/TrashNet_AI/proyecto_final_v2/TrashNet_generalizacion_v2.zip`. El ZIP guarda los tres mejores pesos, la selección y los resultados de validación. Los checkpoints completos para retomar las carreras quedan en `proyecto_final_v2/runs/`. Si se interrumpe Colab, vuelve a ejecutar todas las celdas con la misma carpeta.

El conjunto de prueba oficial de TrashNet de 378 imágenes **ya se evaluó en el experimento original**. Su resultado es histórico. El notebook v2 verifica la integridad de las particiones, calcula métricas de validación y exporta el ZIP. El ZIP experimental se usa con el script de comparación y se mantiene fuera del importador de la aplicación.

## Diagnóstico de desarrollo

Las dos muestras externas anteriores sirvieron para motivar el nuevo aumento. La comparación usa sus predicciones originales y ejecuta la versión v2 sobre los mismos archivos. En la primera, solo se comparan las 36 imágenes de una clase conocida. Para desglosar por fondo, las 36 fotos se anotaron de nuevo a partir de las notas visuales originales, ya que esa muestra se había agrupado por dificultad. Se trata de una codificación retrospectiva con grupos desiguales. La segunda conserva sus 30 fondos sencillos y 30 cotidianos fijados originalmente. [Anotación de fondos de la muestra 1](fondos_diagnostico_v1.csv)

```powershell
./.venv/Scripts/python.exe comparar_generalizacion.py diagnostico "../TrashNet_generalizacion_v2.zip" --descargar
```

La salida se guarda en `entrega/generalizacion_v2/diagnostico/<sha256_del_zip>/` e incluye exactitud, F1 macro, deltas, métricas por clase y fondo y predicciones por foto. Esos resultados se interpretan como diagnóstico, pues las muestras ya se conocían al plantear el experimento.

## Muestra externa reservada

Se fijaron **60 fotos distintas de Wikimedia Commons, diez por clase**, con autor, licencia, etiqueta y fondo. Cuatro archivos tienen un lado menor inferior a 512 píxeles. La muestra incluye empaques fotografiados como representaciones de sus materiales y algunas escenas con varios objetos del mismo material dominante. Es una muestra por conveniencia. El cotejo por SHA-256 y dHash, incluyendo reflexión horizontal para las fotos nuevas, no detectó duplicados contra los 2 527 archivos originales ni contra las 42 y 60 imágenes de las muestras previas. El filtro visual puede omitir ciertas transformaciones de una foto. [Manifiesto fijado](reservada/fuentes.csv) · [Cotejo](reservada/cotejo_duplicados.csv) · [Auditoría](reservada/auditoria.json)

Las fotos se guardan localmente en `external_photos_v3/` y se pueden recuperar con el manifiesto. La evaluación reservada compara el candidato fijado por F1 macro en el ZIP con el ResNet-50 V1 histórico. Los hashes de ambos checkpoints y de la muestra quedan registrados antes de inferir. Una ejecución terminada bloquea una nueva evaluación en esa copia local.

```powershell
./.venv/Scripts/python.exe comparar_generalizacion.py reservada "../TrashNet_generalizacion_v2.zip" --referencia-v1 --descargar
```

Los resultados quedan en `entrega/generalizacion_v2/reservada/`. El umbral de advertencia sigue en 60 %. Las fotos de diagnóstico y reserva no se incorporan a las particiones de entrenamiento. Para regenerar los reportes desde las predicciones ya guardadas, ejecuta `./.venv/Scripts/python.exe resumir_generalizacion.py "../TrashNet_generalizacion_v2.zip"`.

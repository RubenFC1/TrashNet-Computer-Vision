# Diario de Trabajo Reflexivo · Validación final

## Solicitud

Integrar el ZIP del entrenamiento terminado en Colab, verificar las evidencias y el modelo seleccionado, probar la demostración en CPU y publicar los reportes ligeros y la documentación en la rama de integración. El encargo conserva ResNet-50, las particiones y las métricas del experimento.

## Verificaciones y ajustes

- Se importaron los tres checkpoints con el script del proyecto. La carga estricta en CPU, los hashes, el orden de las seis clases y la firma del protocolo coincidieron. La entrega activó ResNet-50 automáticamente. No fue necesario convertir los pesos.
- Se recalcularon las métricas y matrices de las tres arquitecturas a partir de las predicciones exportadas. Se comprobaron las 378 rutas y etiquetas de cada partición evaluada, además de la integridad de los PNG. Se conservaron los reportes y manifiestos del ZIP byte por byte en `reports/final/`.
- Con ResNet-50 se verificaron un ejemplo de cada categoría y un segundo ejemplo de vidrio para el aviso de baja probabilidad. Las predicciones CPU coincidieron con las del ZIP para esas imágenes. El caso de aviso dio aproximadamente 40,28 %. El [registro CPU](../../reports/final/validacion_cpu.csv) conserva las seis probabilidades por imagen. La muestra fue elegida para comprobar la aplicación, sin usarla para estimar el desempeño del modelo.
- Para la demostración, la pantalla identifica el modelo activo, muestra las probabilidades de forma horizontal en una escala fija de 0 a 100 %, separa la orientación de reciclaje y deja el umbral en un panel desplegable. La pestaña de resultados incorpora la gráfica comparativa del ZIP.

Las evidencias históricas del Analista 2 siguen en `reports/analista2/`. El manifiesto en `reports/final/bundle.json` corresponde al paquete completo y conserva los hashes de sus archivos, incluidos los pesos que se mantienen en la entrega local.

## Evaluación externa adicional

Se solicitó contrastar los tres modelos ya entrenados con 42 fotos reales ajenas a TrashNet. Se fijaron fuente, licencia, etiqueta y dificultad antes de inferir, y se cotejaron duplicados mediante hashes. Las consultas por lotes a Wikimedia Commons recibieron una limitación temporal de frecuencia. La búsqueda continuó con menos solicitudes simultáneas y se completaron las 42 fotos.

La evaluación CPU mantuvo los pesos, el modelo activo y el aviso original. ResNet-50 acertó 14 de 36 fotos externas de clases conocidas y señaló cuatro de seis fuera de alcance. Dos entradas fuera de alcance recibieron probabilidades superiores al 97 % sin aviso. Los resultados y las limitaciones se documentaron aparte de TrashNet. [Informe externo](../../reports/external_validation/INFORME.md)

## Segunda evaluación externa

El encargo fue evaluar objetos individuales más cercanos al encuadre de TrashNet, con cinco fondos sencillos y cinco cotidianos por clase. Se revisaron ejemplos del dataset y una muestra adicional de la categoría residual para orientar la búsqueda. Se fijaron 60 fotos de Wikimedia Commons con licencia y se añadió el cotejo contra la muestra anterior, incluido el reflejo horizontal en la comparación visual. El código reutilizó la carga de pesos, el preprocesamiento y el cronometraje originales.

Las 180 inferencias en CPU mostraron una mejora de exactitud en las tres redes frente a la primera muestra externa. EfficientNet-B0 obtuvo 61,67 % y ResNet-50 obtuvo 43,33 %. La dificultad de la clase residual persistió. La comparación conservó los resultados de las dos evaluaciones externas y de TrashNet por separado. Como los mismos objetos no se fotografiaron bajo ambos fondos, el resultado no identifica una causa única para las diferencias. [Segundo informe externo](../../reports/external_validation_v2/INFORME.md)

## Experimento de generalización v2

La segunda muestra motivó un nuevo entrenamiento con cambios moderados de iluminación, geometría, desenfoque y oclusión. Se desplegó en una rama y carpeta de Drive independientes. La validación conserva el mismo preprocesamiento y la misma métrica de selección. Las dos muestras externas ya vistas quedan para diagnóstico. Se fijó y auditó por separado una tercera muestra de 60 fotos sin ejecutar inferencia sobre ella. La prueba original de TrashNet ya fue evaluada y se conserva como referencia histórica. [Protocolo v2](../../reports/generalizacion_v2/PROTOCOLO.md)

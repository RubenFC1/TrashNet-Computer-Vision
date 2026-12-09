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

Tras recibir el ZIP de Colab se pidió comparar las versiones en las muestras de diagnóstico y evaluar en la reserva al candidato y a una referencia fija. Se añadió la referencia histórica al comando de evaluación y se registraron ambos hashes antes de inferir. MobileNetV3-Large V2 acertó 34/60 y ResNet-50 V1 acertó 27/60. Ambos fallaron los diez casos de basura residual. El resultado reservado compara dos cambios a la vez, arquitectura y protocolo. La conclusión sobre los aumentos se reporta por separado a partir del diagnóstico por arquitectura. [Resultados y evidencias V2](../../reports/generalizacion_v2/RESULTADOS.md)

## Cierre técnico · 9 de diciembre de 2026

El equipo solicitó activar MobileNetV3-Large V2, conservar ResNet-50 V1 como respaldo e integrar ambas entregas en la versión final. El importador reconoce el tipo de ZIP, valida configuración, selección y pesos, y guarda V2 en un directorio independiente. La reimportación del ZIP real conservó el puntero V1 y el SHA-256 de sus pesos. En la app el respaldo se elige para la sesión, y V2 carga por defecto cuando está instalado.

La interfaz separa la validación de ambos experimentos, la prueba histórica de TrashNet con V1, las dos muestras externas de diagnóstico y la tercera reservada. Se añadió una guía de captura y un aviso permanente sobre la basura residual, las escenas complejas, los objetos fuera de alcance y los errores que pueden recibir probabilidades elevadas. El umbral de aviso se conserva en 60 %.

Las 17 pruebas automatizadas pasaron. En CPU se comprobaron las seis clases con ejemplos correctos elegidos de la validación original y se confirmó concordancia con las salidas de Colab. Una séptima imagen de validación obtuvo 34,80 % y activó el aviso. Con Streamlit se verificaron la carga de archivos, la visualización de tablas y gráficas, las recomendaciones, la selección del respaldo V1, el rechazo de una imagen inválida y el arranque HTTP. Las siete imágenes son comprobaciones funcionales. La muestra reservada quedó sin nuevas inferencias para este cierre. [Registro de inferencias reales en CPU](../../reports/generalizacion_v2/validacion_cpu_app.csv)

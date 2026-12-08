# Registro de integración para el Diario de Trabajo Reflexivo

## Solicitud del 8 de diciembre de 2026

El coordinador solicitó completar el desarrollo técnico del proyecto universitario para la entrega del 15 de diciembre. El encargo fue conservar TrashNet depurado y las contribuciones del equipo, integrar el trabajo en una rama nueva, entrenar tres CNN mediante un módulo común y preparar un notebook de Colab con GPU T4 para ejecutar el experimento completo. También pidió evaluación reservada de prueba, análisis de errores, Streamlit en español, un importador de resultados, pruebas locales breves y documentación. El encargo reservó las corridas completas para Colab, exigió métricas reales y mantuvo la integración a `main` fuera del alcance de esta tarea.

## Decisiones técnicas y correcciones

- El entrenador del Analista 2 se amplió con la cabeza de MobileNetV3-Large y AMP. Se conservaron el preprocesamiento, ajuste fino completo, pérdida ponderada y cálculo de métricas. La evidencia original de EfficientNet-B0 en CPU permanece en `reports/analista2/`.
- `last.pt` guarda modelo, optimizador, escalador, progreso y estados aleatorios. La mejor época usa un snapshot separado. Si se interrumpe la publicación de reportes, estos se reconstruyen a partir del checkpoint confirmado al reanudar.
- Las firmas de texto normalizan los finales de línea para admitir clones Windows y Linux con el mismo protocolo. Se fijan los hashes de las particiones originales y la revisión de Git de cada experimento.
- La selección se guarda en Drive antes de abrir prueba para calcular métricas. La auditoría previa únicamente comprueba integridad y cobertura. La exportación usa una lista explícita de artefactos, con los tres mejores modelos y sin estados del optimizador ni el dataset.
- El importador verifica las formas de los pesos al cargar las tres arquitecturas y mantiene entregas previas por separado. Streamlit reutiliza las transformaciones de evaluación en CPU.
- Las pruebas con datos artificiales y pesos sin entrenar sirven para comprobar el flujo técnico. Los resultados de la comparación final se obtienen únicamente al ejecutar el notebook sobre TrashNet.

El registro resume el encargo y las decisiones de integración. El [README original del Analista 2](../../README_ANALISTA2.md), su [diario](../diario_analista2_2026-12-04.txt) y su [registro de prompts](analista2_2026-12-04.md) conservan la atribución y el relato de la aportación previa.

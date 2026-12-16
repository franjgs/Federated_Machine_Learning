# Resultados federados

**Estado: histórico, afectado por el error seed/pool y por la procedencia de la caché handcrafted.** La comparación pidió 500 imágenes seed, pero usó 6.423 para seed y 530 para pool. Los escenarios federados y centralizados se refieren a esa partición incorrecta; las métricas se conservan solo para trazabilidad: [comparación logística binaria](binary_logistic_comparison.md).

Registrar commit, extractor/dimensión, clasificador, seed/pool/validación/test por `lesion_id`, clientes y muestreos, rondas/épocas, `server_lr`, scaler, estado y reloj SGD, semilla, versiones, fallos de extracción y balanced accuracy, sensibilidad, especificidad, precision, F1 positivo, ROC-AUC y matriz de confusión. La etiqueta positiva es `1` (`mel`, `bcc`, `akiec`). El test queda fuera de selección. La metadata retiene `dx` original; el mapeo se aplica solo al vector de etiquetas de entrenamiento/evaluación.

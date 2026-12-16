# Resultados federados

**Escenario principal: binario.** La primera comparación logística completa incluye un modelo federado y tres escenarios centralizados comparables para cada extractor. Resultados y particiones: [comparación logística binaria](binary_logistic_comparison.md). Falta revisar la procedencia de la caché handcrafted antes de marcar la corrida como definitiva.

Registrar commit, extractor/dimensión, clasificador, seed/pool/validación/test por `lesion_id`, clientes y muestreos, rondas/épocas, `server_lr`, scaler, estado y reloj SGD, semilla, versiones, fallos de extracción y balanced accuracy, sensibilidad, especificidad, precision, F1 positivo, ROC-AUC y matriz de confusión. La etiqueta positiva es `1` (`mel`, `bcc`, `akiec`). El test queda fuera de selección. La metadata retiene `dx` original; el mapeo se aplica solo al vector de etiquetas de entrenamiento/evaluación.

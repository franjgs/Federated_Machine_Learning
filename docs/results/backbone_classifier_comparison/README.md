# Paquete de resultados: backbones y clasificadores

Este directorio contiene los resultados empaquetados de las doce corridas con
la cohorte fija de referencia. El [informe interpretativo](../configurable_backbones_classifiers.md)
resume los resultados, explica las agregaciones y documenta los comandos de
reproducción. El [smoke test histórico](../historical_configurable_backbones_smoke_test.md)
se conserva fuera de este paquete.

## Archivos

- `table_fixed_0.5.csv`: métricas en test con umbral fijo 0,5.
- `table_validation_f1.csv`: métricas en test con umbral F1 seleccionado solo
  en validación.
- `results_long.csv`: tabla larga con ambas políticas de umbral y cada métrica.
- `run_manifest.csv`: combinación, cohorte, hashes de partición y asignación,
  parámetros del clasificador, normalización, caché y procedencia de extracción
  disponible.
- `compute_cost.csv`: coste de extracción registrado en los sidecars.
- `balanced_accuracy.png`, `auc_roc.png`: comparaciones por extractor,
  clasificador y preprocesamiento.
- `federated_learning_curves.png`: balanced accuracy de validación por ronda.
  El panel de macro-F1 está vacío porque esa métrica no está en los historiales.
- `macro_f1.png`, `sensitivity.png`, `specificity.png`, `pr_auc.png` y
  `extraction_cost.png`: métricas adicionales y coste.

Las doce combinaciones tienen `common_images=9928`,
`full_reference_protocol=True` y test de 1.986 imágenes en el manifiesto.
Los escenarios federados corresponden a `logistic_sgd`; L-BFGS y SVM RBF son
referencias centralizadas. Los hashes permiten identificar las particiones y
asignaciones exactas. Los campos vacíos de procedencia significan que el
sidecar de una caché reutilizada no contenía ese dato; no representan una
medición de cero.

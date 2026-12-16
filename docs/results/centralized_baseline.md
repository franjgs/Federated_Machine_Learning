# Resultados centralizados

**Estado: histórico, afectado por el error seed/pool y por la procedencia de la caché handcrafted.** La corrida pidió 500 imágenes seed, pero la versión previa seleccionó 6.423 para seed y 530 para pool. No representa el escenario seed pequeño previsto. Las métricas se conservan solo para trazabilidad: [comparación logística binaria](binary_logistic_comparison.md).

La comparación de regresión logística contrasta seed-only, federado, centralizado con las mismas imágenes únicas vistas por clientes y centralizado con todo el entrenamiento. Para cada extractor registrar commit; dataset/particiones; imagen común; dimensión y orden; fallos; SGD hiperparámetros y reloj `t_`; normalización; semilla; versiones; balanced accuracy, sensibilidad, especificidad, precision, F1 positivo, ROC-AUC y matriz de confusión. Comparativas centrales planificadas después: SVM RBF y MLP.

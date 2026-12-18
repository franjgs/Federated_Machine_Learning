# Experimentos y resultados

El [experimento de referencia reproducible](reference_experiment/README.md) es una única ejecución con particiones corregidas, caché handcrafted trazable y las tres representaciones. No es una campaña ni una estimación clínica. La [comparación binaria anterior](binary_logistic_comparison.md) se conserva como histórica y está afectada por la asignación invertida de seed/pool (6.423/530 imágenes con `seed_size=500`) y por la procedencia no trazable de la caché handcrafted. La validación acotada de 350 imágenes descrita en [HAM10000 subset pipeline validation](ham10000_subset_validation.md) también es histórica; fue un smoke test multiclase artificialmente balanceado y no estima el rendimiento en la distribución original.

La comparación de [backbones y clasificadores configurables](configurable_backbones_classifiers.md) tiene sus métricas empaquetadas en [`backbone_classifier_comparison/`](backbone_classifier_comparison/README.md), con tablas separadas para umbral fijo y umbral F1 elegido en validación, visualizaciones y manifiesto de trazabilidad.

El smoke test reducido de 403 imágenes se conserva por separado en [el registro histórico](historical_configurable_backbones_smoke_test.md) y queda excluido de las tablas de las doce corridas completas.

El [experimento de referencia con clientes persistentes](persistent_clients_experiment/README.md) guarda calendario, resultados por extractor, métricas, gráficos y estimación de comunicación sin repetir extracción.

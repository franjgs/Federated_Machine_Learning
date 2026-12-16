# Comparación logística binaria de extractores

> **Registro histórico, afectado por un error de partición.** Se solicitó `seed_size=500`, pero la versión previa asignó al seed los índices de entrenamiento devueltos por `StratifiedGroupKFold.split()`: se entrenó con 6.423 imágenes seed y quedaron 530 en pool. Las métricas siguientes describen ese experimento con el seed invertido respecto al protocolo solicitado. Además, la caché handcrafted no tiene manifiesto ni causas por las 87 exclusiones. Se conservan para trazabilidad, no son resultados válidos de la configuración seed/pool prevista y no deben compararse como definitivos. No se recalcularon ni se repitieron en esta corrección.

## Estado y alcance

Corrida binaria anterior conservada como histórico sobre el conjunto completo de metadata disponible. Además de la partición invertida descrita arriba, la caché handcrafted no tenía manifiesto ni causas individuales para las 87 exclusiones. La corrida reutilizó esa caché; no se volvieron a extraer esas características. La validación balanceada de 350 imágenes es un smoke test preliminar multiclase independiente.

Se compararon regresión logística con cuatro escenarios en handcrafted, ResNet18 y fusion. Extractores y particiones usaron los mismos **9.928 `image_id` comunes**, separados por `lesion_id`: seed 6.423, pool 530, validación 989 y test 1.986. No hubo lesiones compartidas entre ningún par de particiones. La clase positiva fue `1` (`mel`, `bcc`, `akiec`); el test contiene 1.596 negativos y 390 positivos.

La intersección no está balanceada artificialmente: su distribución original `dx` fue `nv` 6.651, `bkl` 1.088, `mel` 1.109, `bcc` 507, `akiec` 323, `df` 112 y `vasc` 138. El mapeo experimental configurable de [ham10000_binary_label_map.json](../../configs/ham10000_binary_label_map.json) produce 7.989 ejemplos de clase 0 y 1.939 de clase 1. La clase 1 reúne las etiquetas `mel`, `bcc` y `akiec`; esta última combina queratosis actínica y carcinoma intraepitelial. Es una definición operacional, no una categoría clínica homogénea ni un diagnóstico individual. Metadata, particiones y cachés conservan las siete etiquetas originales. La agrupación debe interpretarse con cautela y requiere justificación/supervisión clínica [protocolo](../methodology/experimental_protocol.md).

La cifra de test corresponde a una sola partición y configuración; no se calcularon intervalos de confianza ni variación entre semillas. Las métricas describen esta corrida y no prueban que diferencias pequeñas sean estadísticamente fiables.

El extractor handcrafted tenía 9.928 filas válidas y 87 exclusiones legacy, ResNet18 10.015 filas sin fallos y fusion 9.928 filas. Fusion se generó concatenando las cachés válidas de sus componentes; no volvió a leer imágenes. Los 87 IDs excluidos de fusion corresponden a su componente handcrafted inválido/ausente. Las matrices se expresan como `[[TN, FP], [FN, TP]]`.

## Métricas en test

Cada celda presenta `balanced accuracy / sensibilidad / especificidad / precision / F1 positivo / ROC-AUC; matriz de confusión`.

| Extractor | Escenario | Métricas (test) |
|---|---|---|
| Handcrafted | Solo seed | 0.5921 / 0.2769 / 0.9073 / 0.4219 / 0.3344 / 0.7370; `[[1448,148],[282,108]]` |
| Handcrafted | Federado | 0.5741 / 0.2128 / 0.9355 / 0.4462 / 0.2882 / 0.7453; `[[1493,103],[307,83]]` |
| Handcrafted | Centralizado, mismas muestras de clientes | 0.5474 / 0.1436 / 0.9511 / 0.4179 / 0.2137 / 0.7022; `[[1518,78],[334,56]]` |
| Handcrafted | Centralizado, todo el entrenamiento | 0.5804 / 0.2667 / 0.8941 / 0.3810 / 0.3137 / 0.6631; `[[1427,169],[286,104]]` |
| ResNet18 | Solo seed | 0.7114 / 0.5256 / 0.8972 / 0.5556 / 0.5402 / 0.8598; `[[1432,164],[185,205]]` |
| ResNet18 | Federado | 0.7185 / 0.5385 / 0.8985 / 0.5645 / 0.5512 / 0.8628; `[[1434,162],[180,210]]` |
| ResNet18 | Centralizado, mismas muestras de clientes | 0.7194 / 0.5333 / 0.9054 / 0.5794 / 0.5554 / 0.8554; `[[1445,151],[182,208]]` |
| ResNet18 | Centralizado, todo el entrenamiento | 0.7166 / 0.5385 / 0.8947 / 0.5556 / 0.5469 / 0.8577; `[[1428,168],[180,210]]` |
| Fusion | Solo seed | 0.6995 / 0.4692 / 0.9298 / 0.6203 / 0.5343 / 0.8625; `[[1484,112],[207,183]]` |
| Fusion | Federado | 0.7076 / 0.4872 / 0.9279 / 0.6230 / 0.5468 / 0.8655; `[[1481,115],[200,190]]` |
| Fusion | Centralizado, mismas muestras de clientes | 0.7271 / 0.5564 / 0.8979 / 0.5711 / 0.5636 / 0.8597; `[[1433,163],[173,217]]` |
| Fusion | Centralizado, todo el entrenamiento | 0.7204 / 0.5385 / 0.9023 / 0.5738 / 0.5556 / 0.8680; `[[1440,156],[180,210]]` |

## Reproducibilidad

El artefacto con configuración completa, versiones, mapeo, fallos, parámetros e IDs de entrenamiento está en [logistic_extractor_comparison.json](../../data/artifacts/logistic_extractor_comparison.json); las particiones comunes están en [logistic_comparison_partitions.csv](../../data/processed/logistic_comparison_partitions.csv). El entorno usado fue `federated-skin-lesion`, PyTorch 2.5.1, Torchvision 0.20.1 y OpenCV 4.10.0. MPS no estaba disponible en esta ejecución; ResNet18 corrió en CPU.

La caché handcrafted preexistente no tenía manifiesto ni registro detallado de fallos; el informe identifica sus filas excluidas como `legacy_cache_excluded`. El reporte registra el commit base, pero el runner y el mapeo tenían cambios locales sin commit durante la corrida. Antes de declarar estos resultados definitivos, conviene revalidar la procedencia de esa caché y guardar una corrida asociada a un estado versionado del código.

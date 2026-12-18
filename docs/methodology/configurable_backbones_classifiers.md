# Backbones y clasificadores configurables

El runner `experiments/run_logistic_extractor_comparison.py` reutiliza el
pipeline de características y las particiones versionadas en
`docs/results/reference_experiment/logistic_comparison_partitions.csv`.
Conserva las siete etiquetas HAM10000 en los datos; la configuración binaria
actual agrupa `nv`, `bkl`, `vasc`, `df` como clase 0 y `mel`, `bcc`, `akiec`
como clase 1. La conversión se aplica en el entrenamiento y evaluación.

## Opciones

| Argumento | Opciones | Predeterminado | Efecto |
|---|---|---|---|
| `--backbone` | `resnet18`, `densenet201` | `resnet18` | Pesos ImageNet congelados, cabeza clasificadora eliminada y pooling global; dimensiones 512 y 1920. |
| `--preprocessing` | `torchvision`, `sonune` | `torchvision` | Transformación del enum de pesos, o resize directo a 224×224 y normalización ImageNet. |
| `--classifier` | `logistic_sgd`, `logistic_lbfgs`, `svm_rbf` | `logistic_sgd` | SGD incremental conserva cuatro escenarios; L-BFGS y SVM RBF son referencias centralizadas con tres conjuntos de entrenamiento. |
| `--partition-file` | CSV | particiones de referencia | Lee image_id, lesion_id, etiqueta y partición sin regenerar divisiones. |
| `--batch-size` | entero positivo | 32 | Tamaño de lote de extracción CNN. MPS se usa automáticamente si está disponible. |
| `--progress-every-batches` | entero ≥ 0 | 10 | Emite un mensaje de progreso cada N lotes; 0 desactiva los mensajes. |
| `--max-images-per-partition` | entero positivo | sin límite | Validación reducida seleccionando grupos completos de `lesion_id`; crea cachés separadas de subconjunto. |

Los clasificadores centralizados reproducen los parámetros de la Tabla 2 de
Sonune et al. (2026): `logistic_lbfgs` usa L2, `C=1`, `solver=lbfgs` y
`max_iter=1000`; `svm_rbf` usa `C=1`, `gamma=scale` y `probability=True`.
El SVM RBF y L-BFGS no se envían al agregador lineal actual. Sus resultados
sirven como referencias centralizadas para la comparación metodológica. El
artículo evalúa siete clases; nuestra tarea principal es binaria, por lo que
la comparación de métricas no es una réplica directa de su tarea.

Todos los escenarios ajustan `StandardScaler` exclusivamente con el seed
hospitalario. El runner conserva las particiones y el pool de referencia; las
asignaciones por cliente y ronda se regeneran determinísticamente con la misma
semilla, orden del pool y parámetros, y se incluyen en el JSON generado. Se
informan umbral fijo 0,5 y umbral optimizado por F1 binario en validación. El
test no participa en la selección del umbral.

## Comandos

Desde la raíz del repositorio y con el entorno Conda `federated-skin-lesion`:

```bash
# ResNet18, SGD federado, cuatro escenarios por representación
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py \
  --backbone resnet18 --classifier logistic_sgd --preprocessing torchvision

# Validación acotada para DenseNet201. No es el experimento definitivo.
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py \
  --backbone densenet201 --classifier logistic_sgd --preprocessing sonune \
  --max-images-per-partition 100

# Comparaciones centralizadas con parámetros Sonune et al.
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py \
  --backbone densenet201 --classifier logistic_lbfgs
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py \
  --backbone densenet201 --classifier svm_rbf

# Medición comparativa por lotes en MPS y CPU, sobre un smoke cache ya generado
conda run -n federated-skin-lesion python experiments/benchmark_backbone_extraction.py \
  --backbone densenet201 --preprocessing sonune --images 64 --batch-size 16
```

Los artefactos nuevos quedan en `data/artifacts/configurable_experiments/`.
Las cachés ResNet18 y ABCD existentes mantienen sus claves históricas;
DenseNet201 y su fusión usan `features_cache.deep_densenet201.parquet` y
`features_cache.fusion_densenet201.parquet` con el preprocesamiento nativo; la
variante Sonune añade `_sonune` a la clave. Los manifiestos identifican
arquitectura, pesos, preprocesamiento, dimensión y versión. El modo reducido
usa claves `.subset` independientes. Las extracciones fallidas se guardan en
archivos `*.failures.csv`. DenseNet201 se extrae solo para los image_id de la
partición fijada. El runner detiene el ajuste si cualquier image_id de esa
cohorte no está disponible en los tres extractores.

La generación es incremental. Cada lote se escribe de forma atómica en un
directorio `*.parquet.partial`; un marcador `done-*.csv` confirma sus
`image_id`. Al volver a ejecutar el mismo comando, el builder valida el hash
del manifiesto y omite los IDs ya completados. Un checkpoint incompatible se
conserva y produce un error explícito. Al completar, el parquet, el manifiesto
y el CSV de fallos se finalizan; un sidecar `*.parquet.provenance.json`
registra lotes, tiempos, tasa de extracción, dispositivo, filas válidas y
fallidas y número de imágenes reanudadas. Los datos parciales no se confunden
con una caché final.

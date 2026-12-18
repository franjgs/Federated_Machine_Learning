# Evaluación de backbones y clasificadores configurables

## Alcance y protocolo

Se comparan ResNet18 y DenseNet201 como extractores CNN congelados, con
preprocesamiento Torchvision o Sonune, y tres clasificadores: regresión
logística SGD, regresión logística L-BFGS y SVM RBF. La tarea es binaria:
clase 0 agrupa `nv`, `bkl`, `vasc`, `df`; clase 1 agrupa `mel`, `bcc`, `akiec`.
Las particiones fijas agrupadas por `lesion_id` contienen 9.928 imágenes en
total (seed 486, pool 6.467, validación 989 y test 1.986). Las doce
combinaciones backbone × preprocesamiento × clasificador usan esa cohorte y
comparten los mismos hashes de partición y asignación registrados en el
[manifiesto](backbone_classifier_comparison/run_manifest.csv).

Se reportan métricas en test con umbral fijo 0,5 y, por separado, con el
umbral F1 elegido solo usando validación. Las tablas siguientes resumen las
métricas del CSV con umbral fijo. Para L-BFGS y SVM RBF solo hay escenarios
centralizados. El smoke test reducido de 403 imágenes se documenta por
separado en [el informe histórico](historical_configurable_backbones_smoke_test.md).

## Resultados de las doce corridas completas

La tabla muestra, para cada una de las doce corridas, la media aritmética de
balanced accuracy, macro-F1, ROC-AUC y PR-AUC sobre los tres extractores
(ABCD + GLCM, Deep y fusión) y los tres escenarios comunes a todos los
clasificadores (seed-only, centralizado con las mismas muestras que el
federado y centralizado con todo el entrenamiento). Así se compara el mismo
conjunto de celdas; se excluye el escenario federado de SGD de esta tabla.
Los datos fuente sin promediar están en
[`table_fixed_0.5.csv`](backbone_classifier_comparison/table_fixed_0.5.csv),
y la segunda política de umbral en
[`table_validation_f1.csv`](backbone_classifier_comparison/table_validation_f1.csv).

| Backbone | Preprocesamiento | Clasificador | Balanced accuracy | Macro-F1 | ROC-AUC | PR-AUC |
|---|---|---|---:|---:|---:|---:|
| ResNet18 | Torchvision | SGD | 0,6585 | 0,6602 | 0,7695 | 0,4536 |
| ResNet18 | Sonune | SGD | 0,6555 | 0,6566 | 0,7653 | 0,4481 |
| ResNet18 | Torchvision | L-BFGS | 0,6650 | 0,6667 | 0,8091 | 0,4969 |
| ResNet18 | Sonune | L-BFGS | 0,6530 | 0,6540 | 0,7982 | 0,4768 |
| ResNet18 | Torchvision | SVM RBF | 0,6831 | 0,6985 | 0,8328 | 0,5796 |
| ResNet18 | Sonune | SVM RBF | 0,6646 | 0,6791 | 0,8271 | 0,5554 |
| DenseNet201 | Torchvision | SGD | 0,6744 | 0,6765 | 0,7872 | 0,5071 |
| DenseNet201 | Sonune | SGD | 0,6647 | 0,6655 | 0,7765 | 0,4702 |
| DenseNet201 | Torchvision | L-BFGS | 0,6800 | 0,6783 | 0,8261 | 0,5431 |
| DenseNet201 | Sonune | L-BFGS | 0,6780 | 0,6732 | 0,8152 | 0,5061 |
| DenseNet201 | Torchvision | SVM RBF | 0,6873 | 0,7004 | 0,8426 | 0,5886 |
| DenseNet201 | Sonune | SVM RBF | 0,6731 | 0,6859 | 0,8370 | 0,5673 |

En el promedio de las celdas comparables, DenseNet201 supera a ResNet18 en
balanced accuracy (0,676 frente a 0,663) y ROC-AUC (0,814 frente a 0,800).
SVM RBF obtiene las mayores medias entre clasificadores (balanced accuracy
0,677; ROC-AUC 0,835), seguido de L-BFGS (0,669; 0,812) y SGD (0,663; 0,775).
Son medias descriptivas de una única partición, no estimaciones de
incertidumbre ni pruebas de significación.

## Gráficos de resultados

![Balanced accuracy con umbral fijo](backbone_classifier_comparison/balanced_accuracy.png)

La figura de balanced accuracy promedia las celdas incluidas en el CSV por
representación, clasificador y preprocesamiento; el eje horizontal separa
ABCD + GLCM, Deep y fusión. Deep y fusión quedan por encima de las
características handcrafted. El gráfico agrega ambos backbones, por lo que la
comparación específica ResNet18/DenseNet201 se debe leer en la tabla de doce
corridas.

![ROC-AUC con umbral fijo](backbone_classifier_comparison/auc_roc.png)

El gráfico ROC-AUC muestra la misma agregación. En Deep y fusión, SVM RBF
tiende a quedar en la parte alta; la extracción handcrafted ofrece menor
discriminación. La tabla numérica conserva el detalle por backbone y corrida.

![Curvas de aprendizaje federado](backbone_classifier_comparison/federated_learning_curves.png)

Las curvas de balanced accuracy de validación muestran una mejora temprana y
posterior estabilización en varias combinaciones, con oscilaciones según
backbone, preprocesamiento y extractor. No hay un aumento monótono común a
todas las curvas. El panel derecho de macro-F1 está vacío porque los CSV de
historial disponibles no contienen esa métrica; el gráfico solo permite
interpretar la evolución de balanced accuracy. La evaluación final de test
no se selecciona a partir de estas curvas.

## Comparaciones específicas

### Federado frente al centralizado equivalente

La siguiente tabla promedia los tres extractores en cada corrida SGD. El
centralizado equivalente entrena con las mismas muestras únicas vistas por
los clientes federados.

| Backbone | Preprocesamiento | BA federado | BA centralizado equivalente | Δ BA | ROC-AUC federado | ROC-AUC centralizado equivalente | Δ ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet18 | Torchvision | 0,656 | 0,679 | −0,024 | 0,786 | 0,756 | +0,030 |
| ResNet18 | Sonune | 0,632 | 0,664 | −0,032 | 0,770 | 0,752 | +0,018 |
| DenseNet201 | Torchvision | 0,659 | 0,701 | −0,042 | 0,790 | 0,783 | +0,007 |
| DenseNet201 | Sonune | 0,662 | 0,688 | −0,026 | 0,785 | 0,772 | +0,014 |

En las doce comparaciones pareadas (dos backbones × dos preprocesamientos ×
tres extractores), la balanced accuracy federada queda en promedio 0,031 por
debajo del centralizado equivalente; la ROC-AUC queda 0,017 por encima. La
diferencia depende del extractor y no permite concluir que uno de los dos
escenarios domine en todas las métricas.

### Torchvision frente a Sonune

Promediando las mismas celdas comparables de las tablas completas, Torchvision
alcanza balanced accuracy 0,675 y ROC-AUC 0,811; Sonune alcanza 0,665 y 0,803.
La diferencia media es pequeña frente a la variación entre clasificadores y
representaciones. Sonune et al. (2026) estudia una clasificación multiclase
de siete clases con protocolo distinto, por lo que sus cifras publicadas no
son directamente comparables con estas métricas binarias.

### Dimensionalidad y coste

| Backbone | Deep | Handcrafted | Fusión |
|---|---:|---:|---:|
| ResNet18 | 512 | 11 | 523 |
| DenseNet201 | 1.920 | 11 | 1.931 |

La representación Deep de DenseNet201 tiene 3,75 veces las dimensiones de
ResNet18; la fusión hereda prácticamente la misma diferencia. En el coste
registrado para MPS, ResNet18/Sonune tardó 231,835 s (42,824 imágenes/s),
DenseNet201/Torchvision 507,451 s (19,564 imágenes/s) y
DenseNet201/Sonune 523,875 s (18,951 imágenes/s), sin imágenes fallidas en
esas extracciones. No hay coste registrado para ResNet18/Torchvision porque
se reutilizó una caché cuyo sidecar no aporta esa medición; el vacío no
equivale a cero. La figura de coste refleja los mismos datos:

![Coste de extracción](backbone_classifier_comparison/extraction_cost.png)

El mayor tamaño de DenseNet201 se acompaña aquí de una extracción más lenta y
de una mejora media modesta en métricas frente a ResNet18. Estas cifras miden
el coste de extracción registrado en este entorno y no el coste de todos los
clasificadores ni una ley general de rendimiento.

## Reproducción

Desde la raíz del repositorio y con el entorno Conda del proyecto, este bloque
ejecuta las doce combinaciones con particiones fijas, los tres extractores y
parámetros del protocolo de referencia. Se especifica MPS porque es el
dispositivo registrado para las extracciones con procedencia disponible.

```bash
for backbone in resnet18 densenet201; do
  for preprocessing in torchvision sonune; do
    for classifier in logistic_sgd logistic_lbfgs svm_rbf; do
      conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py \
        --extractors handcrafted deep fusion \
        --backbone "$backbone" \
        --preprocessing "$preprocessing" \
        --classifier "$classifier" \
        --partition-file docs/results/reference_experiment/logistic_comparison_partitions.csv \
        --device mps --batch-size 32 \
        --seed-size 500 --test-size 0.2 --validation-size 0.1 \
        --rounds 10 --clients 10 --samples-per-client 8 \
        --initial-epochs 20 --local-epochs 1 --random-state 42 --task binary
    done
  done
done
```

Para regenerar únicamente tablas y gráficos a partir de los JSON/CSV ya
producidos, sin extraer características ni volver a entrenar:

```bash
conda run -n federated-skin-lesion python experiments/package_backbone_classifier_comparison.py
```

## Alcance

Las cifras proceden de una sola partición fija. No estiman variabilidad entre
semillas, rendimiento clínico ni generalización externa. La configuración es
un baseline metodológico inspirado por Sonune et al. (2026), no una réplica:
el artículo evalúa siete clases y además usa Grad-CAM, LIME y Occlusion
Sensitivity, que no forman parte de este experimento. Referencia: Sonune, B.
S. et al., [Interpretable Skin Cancer Identification Using a Hybrid Deep
Learning and XAI Framework on HAM10000](https://doi.org/10.3390/bioengineering13060677).

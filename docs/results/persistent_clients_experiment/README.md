# Experimento con clientes edge persistentes

## Configuración y cohorte

Se ejecutó clasificación binaria con `SGDClassifier` sobre ABCD + GLCM,
ResNet18 y fusión, usando las particiones versionadas de referencia. Se
reutilizaron las cachés existentes: no se extrajeron características. La
cohorte tiene 9.928 imágenes: 486 seed hospitalarias, 6.467 en el pool, 989
de validación y 1.986 de test. Entrenamiento: 10 rondas, 10 nodos por ronda,
20 épocas de seed, una época local, `server_lr=0.3` y `random_state=42`.

El pool contiene **4.846 nodos**, uno por `lesion_id`. El calendario, creado
sin consultar etiquetas, asigna **100 participaciones** a **99 nodos únicos**:
98 nodos participan una vez, uno participa dos veces y 4.747 no participan.
Cada participación usa todas las imágenes de la lesión; entre los nodos
seleccionados el tamaño local tiene mínimo 1, mediana 1, media 1,394 y máximo
3 imágenes. El pool completo tiene media 1,335 y máximo 6 imágenes por nodo.
La unión única de imágenes del pool utilizadas comprende 138 imágenes.
Sumadas al seed, el centralizado equivalente utiliza exactamente 624 imágenes
y 471 lesiones. El centralizado completo usa las 6.953 imágenes de seed + pool.

HAM10000 no identifica inequívocamente pacientes. Por tanto, esto representa
un paciente simulado por lesión, no una identidad humana verificada.

## Resultados en test

Cada celda presenta **balanced accuracy / ROC-AUC** con umbral fijo 0,5.
El test tiene 1.986 imágenes en todos los escenarios.

| Representación (dimensión) | Hospital inicial | Federado | Centralizado equivalente | Centralizado completo |
|---|---:|---:|---:|---:|
| ABCD + GLCM (11) | 0,565 / 0,560 | 0,575 / 0,589 | 0,569 / 0,599 | 0,605 / 0,761 |
| ResNet18 (512) | 0,670 / 0,826 | 0,669 / 0,829 | 0,718 / 0,830 | 0,686 / 0,835 |
| Fusión (523) | 0,675 / 0,835 | 0,682 / 0,838 | 0,707 / 0,836 | 0,689 / 0,841 |

Las métricas completas —incluidas sensibilidad, especificidad, precisión,
F1, macro-F1 y PR-AUC— están en [`metrics.csv`](metrics.csv) y
[`metrics_long.csv`](metrics_long.csv). El calendario reproducible y trazable
por ronda, cliente, lesión e imágenes está en
[`participation_calendar.csv`](participation_calendar.csv). Estadísticas de
población y frecuencias están en
[`participation_summary_by_extractor.json`](participation_summary_by_extractor.json).
La configuración, versiones, hashes de partición/calendario y trazas de caché
se registran en [`run_manifest.json`](run_manifest.json).
Las etiquetas por nodo solo se publican en
[`client_population_offline.csv`](client_population_offline.csv) para
evaluación offline.

### Lectura de resultados

La representación profunda supera claramente a ABCD + GLCM en los escenarios
inicial y federado: la balanced accuracy federada es 0,669 para ResNet18 frente
a 0,575 para handcrafted. La fusión obtiene la mayor balanced accuracy
federada (0,682) y ROC-AUC (0,838). El centralizado equivalente supera al
federado en balanced accuracy para Deep y Fusión; al promediar las tres
representaciones, su balanced accuracy aventaja al federado en 0,023 y su
ROC-AUC en 0,003. La diferencia entre esos dos escenarios no es uniforme por
representación: el federado supera al centralizado equivalente en handcrafted
por 0,006 de balanced accuracy, mientras que los resultados Deep y Fusión
favorecen al centralizado equivalente.

El centralizado completo obtiene la mejor ROC-AUC en Deep y Fusión (0,835 y
0,841) y mayor balanced accuracy en handcrafted (0,605). Estos escenarios
usan más imágenes que el equivalente, así que no aíslan el efecto del
entrenamiento federado.

![Balanced accuracy por representación y escenario](balanced_accuracy.png)

![ROC-AUC por representación y escenario](roc_auc.png)

![Macro-F1 por representación y escenario](macro_f1.png)

La curva de validación federada muestra que el entrenamiento mejora
principalmente las representaciones Deep y de fusión frente a handcrafted,
con cambios modestos entre rondas y sin selección del número de rondas a
partir del test. Las curvas son diagnósticas sobre validación.

![Balanced accuracy de validación por ronda](federated_validation.png)

![Distribución de tamaño local y frecuencia de participación](client_distribution.png)

### Actualizaciones y comunicación estimada

Se aplicaron **100 actualizaciones de cliente** (10 clientes por ronda × 10
rondas). El agregador existente pondera por número de muestras locales. El
volumen estima descarga y subida de coeficientes e intercepto float64 por
actualización; excluye metadatos, serialización, red y cualquier protección
criptográfica.

| Representación | Dimensión | Bytes estimados por actualización bidireccional | Bytes en 100 actualizaciones |
|---|---:|---:|---:|
| ABCD + GLCM | 11 | 192 | 19.200 |
| ResNet18 | 512 | 8.208 | 820.800 |
| Fusión | 523 | 8.384 | 838.400 |

Los datos por representación están en
[`communication_estimates.csv`](communication_estimates.csv). La alternativa
de ponderar por cliente daría el mismo peso a cada nodo, con independencia de
cuántas imágenes tenga; queda como comparación metodológica futura.

## Reproducción

Desde la raíz del proyecto y con el entorno Conda `federated-skin-lesion`.
El modo persistente requiere las cachés compatibles ya presentes; si faltan,
el runner se detiene sin volver a extraer características.

```bash
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py \
  --extractors handcrafted deep fusion \
  --backbone resnet18 --preprocessing torchvision --classifier logistic_sgd \
  --partition-file docs/results/reference_experiment/logistic_comparison_partitions.csv \
  --client-mode persistent --device auto --batch-size 32 \
  --rounds 10 --clients 10 --initial-epochs 20 --local-epochs 1 \
  --random-state 42 --task binary

conda run -n federated-skin-lesion python experiments/package_persistent_clients_experiment.py
```

## Limitaciones y siguiente fase

Una única partición y semilla no permiten estimar variabilidad. La asignación
un paciente por lesión es una aproximación impuesta por HAM10000 y la
participación uniforme no modela disponibilidad de dispositivos. El volumen
de comunicación es una estimación del estado del modelo, no una medición de
red. El simulador se ejecuta en un solo proceso y no ofrece privacidad formal.

TEE, cifrado homomórfico, agregación criptográfica segura y privacidad
diferencial quedan fuera de esta implementación y son temas para la fase
siguiente. No se afirma que proteger únicamente el tránsito de las
actualizaciones o preservar el identificador de nodo proteja el modelo
hospitalario ni los datos del paciente.

# Experimento de referencia reproducible

## Objetivo del experimento

Comprobar el flujo de clasificación binaria de HAM10000 y ofrecer una primera
comparación entre ABCD + GLCM, ResNet18 y su fusión, bajo escenarios inicial,
centralizado y federado. Forma parte del trabajo de diseño, implementación y
evaluación del protocolo hospital-edge: el objetivo del sistema es mejorar el
clasificador hospitalario con actualizaciones locales realimentadas por
etiquetas confirmadas por profesionales, sujeto a requisitos de privacidad del
modelo y de los datos de los usuarios.

Esta ejecución usa una simulación local. No implementa nodos edge aislados,
confirmación clínica, transporte de actualizaciones protegidas ni garantías de
privacidad. HAM10000 es el caso experimental; no es una validación clínica.

## Configuración del sistema

Para el significado detallado, los valores por defecto y los efectos esperados
al variar parámetros, consulta la [guía de configuración del
experimento](../../methodology/experiment_configuration.md).

La referencia se ejecutó en `feature/modular-feature-extraction`, commit
`642afbe95a2d5bd1374b63c18b1547ffbbe6412e`, con tarea binaria, regresión
logística incremental (`SGDClassifier`, `log_loss`), `random_state=42` y los
tres extractores obligatorios. Se solicitaron 500 imágenes seed; el
agrupamiento por `lesion_id` produjo 486.

| Parámetro | Valor de referencia |
|---|---:|
| Seed objetivo / efectivo | 500 / 486 imágenes |
| Test / validación | 0,2 / 0,1 |
| Rondas | 10 |
| Clientes simulados por ronda | 10 |
| Imágenes por cliente y ronda | 8 |
| Épocas iniciales / locales | 20 / 1 |
| `class_bias` / `server_lr` | 0,6 / 0,3 |

Las particiones comunes a los tres extractores suman 9.928 imágenes: seed 486,
pool 6.467, validación 989 y test 1.986. Se mantuvieron juntas las imágenes de
cada lesión y se verificó ausencia de solapamiento entre particiones. La seed
contiene las siete etiquetas HAM10000. Cada ronda asigna hasta 80 imágenes
distintas entre sus clientes; puede haber imágenes repetidas entre rondas.
El JSON original registra la unión de 699 `image_id` vistos por clientes, pero
no conserva la asignación de cada imagen por ronda/cliente. La traza
`client_assignments.csv` reconstruye esa asignación usando el pool en su orden
versionado, `MobileFleetSimulator`, seed 42 y los parámetros anteriores. Su
unión coincide exactamente con los 699 IDs del JSON original; las pruebas
regeneran y comparan las 800 filas de la traza.

La caché handcrafted legacy no tenía manifiesto ni causas de fallo; para esta
referencia se regeneró solamente esa representación, obteniendo 9.928 filas
válidas y 87 fallos registrados. La caché ResNet18 existente tenía manifiesto
compatible (`torchvision-resnet18-v1`), 10.015 filas y 512 features; se reutilizó
sin repetir la extracción. Fusión concatena las 11 características handcrafted
y las 512 deep y tiene 9.928 filas comunes. El informe JSON conserva versiones,
configuración, métricas y detalles de representación.

## Instrucciones de reproducción

HAM10000 debe estar en `data/raw/ham10000/`, con `HAM10000_metadata.csv` en la
carpeta y los JPG en `dataset/`. El metadata empleado contenía 10.015 imágenes
y tenía SHA-256
`06aee5e603d313ba69de38263053c792a1dff030eb9c44a96ceb477ceefb99a5`.

### Instalación nueva, sin cachés

1. Crea el entorno Conda y coloca HAM10000 en la ruta indicada:

   ```bash
   conda env create -f environment.yml
   ```

2. Desde la raíz del repositorio, prepara la caché handcrafted trazable y
   cópiala a la ruta estándar que usa el runner:

   ```bash
   conda run -n federated-skin-lesion python docs/results/reference_experiment/prepare_handcrafted_cache.py
   cp data/processed/reference_handcrafted_cache.parquet data/processed/features_cache.parquet
   cp data/processed/reference_handcrafted_cache.parquet.json data/processed/features_cache.parquet.json
   cp data/processed/reference_handcrafted_cache.failures.csv data/processed/features_cache.failures.csv
   ```

3. Sin caché ResNet18 compatible, el runner extraerá esa representación y
   necesitará descargar los pesos ImageNet V1 de Torchvision. Construirá fusion
   a partir de las cachés handcrafted y deep.

### Instalación con resultados históricos que conservar

El script anterior crea una caché separada y no sobrescribe la legacy. Antes de
copiarla sobre `features_cache.parquet` y correr el runner, conserva las cachés
handcrafted/fusion existentes (incluidos manifiestos y fallos),
`data/processed/logistic_comparison_partitions.csv` y los informes
`data/artifacts/logistic_extractor_comparison.json` y
`data/artifacts/logistic_validation_history.csv`. Tras copiar los resultados
nuevos a esta carpeta, restaura esos archivos. Esta fue la ruta aplicada en la
ejecución documentada; la caché deep era válida y se reutilizó.

### Ejecutar y archivar

En ambos casos, desde la raíz, ejecuta la misma configuración:

```bash
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py \
  --extractors handcrafted deep fusion \
  --seed-size 500 --rounds 10 --clients 10 --samples-per-client 8 \
  --initial-epochs 20 --local-epochs 1 --test-size 0.2 \
  --validation-size 0.1 --random-state 42 --task binary
```

Copia los artefactos generados y vuelve a formar la tabla CSV y las figuras:

```bash
cp data/artifacts/logistic_extractor_comparison.json docs/results/reference_experiment/
cp data/artifacts/logistic_validation_history.csv docs/results/reference_experiment/
cp data/processed/logistic_comparison_partitions.csv docs/results/reference_experiment/
conda run -n federated-skin-lesion python docs/results/reference_experiment/package_results.py
```

Los datos y las cachés generadas bajo `data/` no se versionan.

## Tabla de resultados

Métricas sobre el mismo conjunto test de 1.986 imágenes. La etiqueta positiva
`1` agrupa `mel`, `bcc` y `akiec` según el mapa experimental del proyecto.

| Extractor | Escenario | Balanced acc. | Macro-F1 | Sensibilidad | Especificidad | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Handcrafted | Inicial (seed) | 0,562 | 0,553 | 0,356 | 0,767 | 0,565 |
| Handcrafted | Federado | 0,601 | 0,607 | 0,326 | 0,877 | 0,682 |
| Handcrafted | Centralizado (mismas muestras) | 0,577 | 0,560 | 0,410 | 0,743 | 0,598 |
| Handcrafted | Centralizado (todo train) | 0,605 | 0,622 | 0,267 | 0,942 | 0,761 |
| Deep | Inicial (seed) | 0,670 | 0,686 | 0,421 | 0,919 | 0,826 |
| Deep | Federado | 0,672 | 0,686 | 0,431 | 0,913 | 0,835 |
| Deep | Centralizado (mismas muestras) | 0,731 | 0,715 | 0,605 | 0,857 | 0,833 |
| Deep | Centralizado (todo train) | 0,686 | 0,699 | 0,462 | 0,911 | 0,835 |
| Fusion | Inicial (seed) | 0,675 | 0,690 | 0,433 | 0,916 | 0,835 |
| Fusion | Federado | 0,693 | 0,706 | 0,472 | 0,914 | 0,843 |
| Fusion | Centralizado (mismas muestras) | 0,701 | 0,702 | 0,518 | 0,885 | 0,833 |
| Fusion | Centralizado (todo train) | 0,678 | 0,694 | 0,438 | 0,918 | 0,841 |

## Comparación de prestaciones

![Balanced accuracy de test por extractor y escenario](balanced_accuracy.png)

El gráfico permite comparar la balanced accuracy del test para el clasificador
inicial del hospital, el escenario federado y los dos controles centralizados.
Cada grupo de barras corresponde a una representación con el mismo conjunto de
test. Es una comparación de esta partición y semilla.

![ROC-AUC de test por extractor y escenario](roc_auc.png)

ROC-AUC resume la capacidad de ordenar positivos por encima de negativos a
distintos umbrales. El gráfico ofrece otra vista de los mismos cuatro
escenarios y extractores; no mide calibración ni sustituye las métricas de
sensibilidad/especificidad.

Los valores permiten describir esta ejecución concreta: por ejemplo, las
diferencias observadas entre escenarios y representaciones están condicionadas
por esta partición, este seed y este entrenamiento. No permiten declarar un
extractor o escenario ganador en general.

## Evolución del aprendizaje federado

![Balanced accuracy de validación por ronda federada](validation_by_round.png)

La curva muestra la balanced accuracy de validación tras cada una de las diez
rondas para cada representación. Sirve para inspeccionar la trayectoria y sus
variaciones durante la simulación; la validación es solo diagnóstica, no activa
parada temprana y no selecciona el modelo que se evalúa en test.

## Interpretación y limitaciones

- Es una única ejecución, con una semilla y una partición. No estima variación
  entre semillas ni incertidumbre estadística.
- HAM10000 presenta desbalance y procedencias clínicas limitadas. El mapeo
  binario es una decisión experimental, no una definición clínica universal.
- Los extractores permanecen fijos; únicamente se entrena y federa el
  clasificador. Las prestaciones no evalúan CNN end-to-end.
- La simulación no implementa nodos hospital-edge separados ni protecciones
  criptográficas o garantías formales de privacidad.
- Los informes anteriores se conservan como históricos y siguen señalados por
  el error de asignación seed/pool y la procedencia no trazable de la caché
  handcrafted antigua.

El CSV `metrics.csv`, las particiones, el historial y el JSON íntegro de
configuración están en esta carpeta. No se realizó optimización de
hiperparámetros ni una campaña experimental adicional.

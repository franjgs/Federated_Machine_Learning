# Handover de Macario a Macabro

**Fecha:** 2026-12-16
**Rama:** `feature/modular-feature-extraction`
**Estado:** desarrollo modular y primera comparación logística binaria completa. No se ha hecho merge.

## Objetivos y alcance del TFG

El TFG estudia una arquitectura experimental para clasificación asistida de lesiones cutáneas con HAM10000, visión artificial, Edge Computing y aprendizaje federado. El objetivo del software es comparar representaciones de imagen y entrenamiento centralizado/federado de forma reproducible, manteniendo las imágenes y etiquetas locales a cada cliente en el escenario conceptual.

La implementación actual es una simulación offline en un proceso Python. No es un despliegue clínico ni una red de clientes/servidor real, y el aprendizaje federado por sí solo no proporciona privacidad. El escenario experimental principal quedó fijado como **clasificación binaria con regresión logística** sobre extractores handcrafted, deep y fusion. La clasificación de siete clases originales sigue disponible como extensión posterior.

## Arquitectura modular y estado

- `src/federated_skin/config/`: parámetros y rutas del proyecto.
- `src/federated_skin/data/`: carga de metadata, construcción/caché de características y particiones agrupadas por `lesion_id`.
- `src/federated_skin/vision/`: pipeline existente ABCD+GLCM, contrato común de extractores, ResNet18 congelado y concatenación fusion.
- `src/federated_skin/models/feature_models/`: clasificador lineal incremental con `SGDClassifier(loss="log_loss")`, scaler y estado de optimizador; MLP heredado disponible.
- `src/federated_skin/federation/`: simulador de clientes, agregación y comparación de cuatro escenarios: seed-only, federado, centralizado con las mismas imágenes únicas vistas por los clientes y centralizado con todo el entrenamiento.
- `src/federated_skin/reporting/`: métricas binarias/multiclase y reporting.
- `src/federated_skin/edge/` y `server/`: interfaces de dirección futura; no son transporte distribuido. El antiguo envío de vector y etiqueta está deshabilitado y el servidor lo rechaza.
- `experiments/run_logistic_extractor_comparison.py`: runner principal; binario por defecto, `--task multiclass` para la extensión. Reutiliza cachés de componentes y fusion concatena sus filas válidas.
- `experiments/validate_ham10000_subset.py`: smoke test histórica acotada; no es resultado final.

## Cambios respecto a la rama original

- Modularización/documentación del código, con interfaces explícitas para handcrafted, ResNet18 y fusion.
- Corrección de `remove_small_objects` a `min_size=800`; registro y exclusión de vectores inválidos.
- Cachés separadas por extractor, con manifiestos y registro de fallos cuando se generan con el builder actual. Fusion exige componentes válidos y la versión nueva evita reutilizar su caché anterior.
- Particiones `seed/pool/validation/test` por `lesion_id`, una cohorte común entre extractores y test reservado para evaluación final.
- Comparación logística centralizada/federada y métricas de sensibilidad, especificidad, precision, F1 positivo, ROC-AUC y matriz de confusión, además de balanced accuracy.
- Persistencia del reloj/configuración de SGD para que el estado de aprendizaje incremental sobreviva a guardado y agregación.
- Desactivación del protocolo edge legacy que enviaba features y etiqueta; el servidor rechaza paquetes que contengan esos campos.
- Entorno fijado en `environment.yml` con canal único conda-forge, `nodefaults`, sin wheels adicionales.
- Tarea binaria configurable en `configs/ham10000_binary_label_map.json`; las siete etiquetas `dx` originales permanecen en metadata, cachés y particiones.

## Resultados binarios y limitaciones

**Registro histórico afectado por el bug de particionado corregido en esta revisión:** la corrida solicitó `seed_size=500`, pero asignó 6.423 imágenes a seed y 530 a pool. No representa la configuración prevista. Las particiones agrupadas sí tuvieron cero solapamiento de lesiones. La cohorte común conservó el desbalance de HAM10000: `nv` 6.651, `bkl` 1.088, `mel` 1.109, `bcc` 507, `akiec` 323, `df` 112 y `vasc` 138. El test tuvo 1.596 casos de clase 0 y 390 de clase 1. Estas cifras y métricas se conservan solo para trazabilidad, además de estar limitadas por la caché handcrafted sin procedencia detallada.

La clase 0 agrupa `nv`, `bkl`, `vasc`, `df`; la clase 1 reúne `mel`, `bcc`, `akiec`. `akiec` combina queratosis actínica y carcinoma intraepitelial; la agrupación es una definición operacional experimental, no una categoría clínica homogénea ni una afirmación diagnóstica. Las métricas completas de los cuatro escenarios y matrices están en [binary_logistic_comparison.md](../results/binary_logistic_comparison.md); los números resumidos son:

| Extractor | Escenario | Balanced accuracy | Sensibilidad | Especificidad | Precision | F1 clase 1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Handcrafted | Solo seed | 0.5921 | 0.2769 | 0.9073 | 0.4219 | 0.3344 | 0.7370 |
| Handcrafted | Federado | 0.5741 | 0.2128 | 0.9355 | 0.4462 | 0.2882 | 0.7453 |
| Handcrafted | Centralizado, mismas muestras | 0.5474 | 0.1436 | 0.9511 | 0.4179 | 0.2137 | 0.7022 |
| Handcrafted | Centralizado, todo train | 0.5804 | 0.2667 | 0.8941 | 0.3810 | 0.3137 | 0.6631 |
| ResNet18 | Solo seed | 0.7114 | 0.5256 | 0.8972 | 0.5556 | 0.5402 | 0.8598 |
| ResNet18 | Federado | 0.7185 | 0.5385 | 0.8985 | 0.5645 | 0.5512 | 0.8628 |
| ResNet18 | Centralizado, mismas muestras | 0.7194 | 0.5333 | 0.9054 | 0.5794 | 0.5554 | 0.8554 |
| ResNet18 | Centralizado, todo train | 0.7166 | 0.5385 | 0.8947 | 0.5556 | 0.5469 | 0.8577 |
| Fusion | Solo seed | 0.6995 | 0.4692 | 0.9298 | 0.6203 | 0.5343 | 0.8625 |
| Fusion | Federado | 0.7076 | 0.4872 | 0.9279 | 0.6230 | 0.5468 | 0.8655 |
| Fusion | Centralizado, mismas muestras | 0.7271 | 0.5564 | 0.8979 | 0.5711 | 0.5636 | 0.8597 |
| Fusion | Centralizado, todo train | 0.7204 | 0.5385 | 0.9023 | 0.5738 | 0.5556 | 0.8680 |

**Limitaciones importantes:**

- La caché handcrafted reutilizada es legacy, no tiene manifiesto ni causas individuales para las 87 filas excluidas. Se verificó que sus 11 columnas no contienen valores no finitos ni filas nulas, pero falta revalidar su procedencia antes de llamar definitivos a los resultados.
- ResNet18 tuvo 10.015 filas; fusion y handcrafted, 9.928. La comparación y las métricas usan la intersección exacta. La clase positiva está desbalanceada; sensibilidad y F1 deben leerse junto con especificidad y ROC-AUC.
- El reporte registra el commit base, pero el runner/configuración aún tenían cambios locales durante la corrida. Conviene reproducir desde un estado versionado, tras revisar la caché handcrafted.
- La corrida completa usó PyTorch 2.5.1/Torchvision 0.20.1, pero MPS no estaba disponible en ese runtime; ResNet18 corrió en CPU.
- La comparación de subconjunto de 350 imágenes, con 50 por cada `dx`, está balanceada artificialmente y es una validación multiclase preliminar. No representa la distribución original de HAM10000.
- La ruta image-based conserva un flujo legacy de partición distinto; revisar antes de interpretar esa línea como comparable. No se usó en la tabla binaria.

## Pruebas

Estado comunicado desde Macario antes de esta revisión: 12 tests superados. En la revisión actual se ejecutó `conda run -n federated-skin-lesion python -m pytest -q`: **15 tests superados**, incluidos los casos de regresión para seed menor/mayor al 50 %, tamaño aproximado, cobertura, clases, disjunción y reproducibilidad. `git diff --check` también pasó.

## Entorno Conda

`environment.yml` declara el entorno `federated-skin-lesion`, Python 3.11.9 y solo conda-forge con `nodefaults`: NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, scikit-image 0.24.0, OpenCV 4.10.0, PyArrow 18.1.0, Pillow 11.0.0, Matplotlib 3.9.2, joblib 1.4.2, pytest 8.3.4, PyTorch 2.5.1 y Torchvision 0.20.1. No contiene instalaciones pip.

En Macabro, activar/verificar el entorno antes de trabajar; no asumir que el Python base es el correcto:

```bash
conda env create -f environment.yml
conda activate federated-skin-lesion
which python
echo "$CONDA_PREFIX"
python -c "import sys, torch, torchvision; print(sys.executable); print(torch.__version__); print(torchvision.__version__); print(torch.backends.mps.is_available())"
```

## Datos, cachés y artefactos fuera de Git

`.gitignore` excluye `data/`, el notebook local `notebooks/skin_lesions_classifier.ipynb`, bytecode y otros temporales. Revisado el árbol candidato a Git: no hay datasets, cachés pesadas, temporales ni credenciales entre los archivos que se van a incorporar.

Transferir separadamente a Macabro por un medio local/seguro:

1. **Imprescindible para reproducir** `data/raw/ham10000/HAM10000_metadata.csv` y `data/raw/ham10000/dataset/` (imágenes HAM10000; el directorio raw completo ocupa aproximadamente 5,3 GB en Macario).
2. **Cachés de características reutilizables** dentro de `data/processed/`:
   - `features_cache.parquet` (handcrafted, legacy sin manifiesto; conservar esta advertencia).
   - `features_cache.deep.parquet`, `.json` y `.failures.csv`.
   - `features_cache.fusion.parquet`, `.json` y `.failures.csv`.
   - `logistic_comparison_partitions.csv`.
   En conjunto, el directorio procesado ocupa aproximadamente 75 MB.
3. **Resultados generados** en `data/artifacts/`, especialmente `logistic_extractor_comparison.json` y `logistic_validation_history.csv`; el directorio ocupa aproximadamente 2,4 MB e incluye además artefactos históricos del experimento anterior.
4. **Opcionales/legacy:** `data/raw/ham10000/alexnet_weights.h5`, `segmented_region_*.pkl` y `notebooks/skin_lesions_classifier.ipynb`, solo si se desea preservar la línea image-based/notebook antigua.
5. **Pesos Torchvision fuera del repositorio:** `/Users/fran/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`. Si no se transfiere, Torchvision puede volver a descargar los pesos al ejecutar deep/fusion.

Las cachés y reportes de `data/` están ignorados deliberadamente, por lo que un `git clone` no los traerá.

## Comandos de reproducción

Desde la raíz del repo, la verificación de pruebas usa el entorno especificado:

```bash
conda run -n federated-skin-lesion python -m pytest -q
```

El runner de comparación completa puede extraer características si las cachés no están; no es una verificación de instalación. Solo iniciar una nueva corrida cuando el protocolo esté acordado. Usa el mapeo binario por defecto. Para la extensión de siete clases:

```bash
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py --task multiclass
```

Para un mapeo binario configurable:

```bash
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py --task binary --binary-label-map configs/ham10000_binary_label_map.json
```

Requiere metadata e imágenes locales en `data/raw/ham10000/`; si las cachés deep/fusion no están transferidas, tardará en extraer features. La conversión a binario no altera metadata ni requiere extracción adicional cuando están disponibles las cachés. El runner escribe el reporte en `data/artifacts/` y la asignación de particiones en `data/processed/`.

## Revisión documental y bibliográfica

En esta fase se revisaron las referencias anotadas, el protocolo experimental, la privacidad y la hoja de ruta. Se añadieron claves BibTeX a las entradas anotadas, se registró la consulta del estado de Khreis et al. (2026) y se corrigió el lenguaje clínico del mapeo binario, en especial `akiec`. Los documentos ahora explicitan que HAM10000 tiene múltiples imágenes por algunas lesiones y fuentes limitadas, y que una única corrida no aporta intervalos de confianza ni variación entre semillas. La trazabilidad de la caché handcrafted sigue pendiente; no se repitieron extracción ni experimentos.

# Aprendizaje federado para lesiones cutáneas

Este repositorio acompaña el TFG de Paula Calvo sobre Edge Computing y aprendizaje federado aplicado a imágenes dermatoscópicas. La meta es estudiar cómo un hospital puede mejorar progresivamente un clasificador manteniendo las imágenes, sus características y las etiquetas confirmadas en el nodo edge. HAM10000 se utiliza como caso de prueba de concepto; el sistema no es un producto clínico validado.

## Escenario del proyecto

```mermaid
flowchart LR
    H[Hospital: modelo inicial] -->|modelo global| E[Nodo edge]
    E --> I[Imagen privada]
    I --> X[Extractor fijo]
    X --> P[Clasificación preliminar]
    P --> C[Profesional confirma etiqueta]
    C --> U[Actualización local del clasificador]
    U -->|parámetros del clasificador| A[Agregación hospitalaria]
    A --> H
```

La simulación actual representa los nodos en un único proceso Python. La imagen, el vector extraído y la etiqueta local permanecen en el dataset del proceso simulado; la agregación existente recibe parámetros del clasificador. Se deshabilitó el método legacy que empaquetaba features y etiquetas para el hospital, y el placeholder del servidor ahora los rechaza. Esto no equivale a una implementación de transporte seguro: el aprendizaje federado por sí solo no garantiza privacidad.

## Tres decisiones distintas

El proyecto separa **cómo representar la imagen**, **qué clasificador usar** y **dónde entrenarlo**. El escenario experimental principal es la clasificación binaria con regresión logística; la clasificación de las siete etiquetas HAM10000 se conserva como extensión multiclase posterior.

Las familias de métodos de clasificación que aparecen en la literatura son:

1. **Handcrafted features:** reglas de procesamiento visual convierten la imagen en medidas diseñadas manualmente y un modelo ML clasifica el vector.
2. **End-to-end deep learning:** una red neuronal aprende la representación y el clasificador a la vez desde la imagen.
3. **Deep feature extraction:** una CNN ya entrenada convierte la imagen en un vector fijo; un clasificador separado aprende sobre ese vector.
4. **Feature fusion:** se concatenan características manuales y neuronales antes de clasificar.

## Arquitectura feature-based

```mermaid
flowchart TD
    IMG[Imagen en el nodo] --> EX{Extractor fijo}
    EX --> HC[Handcrafted: 11 ABCD + GLCM]
    EX --> DE[Deep: CNN preentrenada congelada]
    HC --> FU[Fusion: concatenación]
    DE --> FU
    HC --> V[Vector de características]
    DE --> V
    FU --> V
    V --> CL{Clasificador intercambiable}
    CL --> SGD[SGD Logistic Regression]
    CL --> SVM[SVM RBF centralizada, fase posterior]
    CL --> MLP[MLP, fase posterior]
    SGD --> FL{Entrenamiento}
    FL --> CENT[Centralizado]
    FL --> FED[Federado: se actualiza el clasificador]
```

El baseline manual existente se conserva en `vision/feature_extraction.py`: tres variables de forma, tres de color, una de diámetro y cuatro propiedades GLCM. El extractor deep usa ResNet18 con pesos congelados y preprocesamiento asociado a los pesos; el sistema consulta el ancho real del embedding. La dimensión de fusión se deriva de las dimensiones de sus dos componentes. El vector y su orden se registran en el manifiesto de caché.

## Aprendizaje federado

El hospital entrena el modelo inicial y distribuye el clasificador. Los clientes simulados reciben la misma transformación de normalización y el mismo extractor fijo, actualizan localmente el clasificador y el servidor combina sus parámetros mediante la agregación ponderada ya presente en el proyecto. El extractor no se entrena ni se agrega. Para HAM10000, las particiones experimentales se agrupan por `lesion_id`.

La comparación logística principal evalúa tres extractores (handcrafted, ResNet18 y fusion) en cuatro casos: modelo inicial con seed hospitalario; federado; centralizado con el seed y las mismas imágenes únicas vistas por los clientes; y centralizado con todos los datos de entrenamiento disponibles. La comparación utiliza la intersección de `image_id` procesados correctamente y las mismas particiones agrupadas por `lesion_id`. Cada extractor conserva su registro de fallos.

No se elige checkpoint usando test. El conjunto de validación puede monitorizar las rondas; el test se reserva para evaluación final. Las etiquetas originales `dx` se conservan en metadata y particiones. Solo para entrenar y medir se aplica el mapeo configurable de [ham10000_binary_label_map.json](configs/ham10000_binary_label_map.json): clase 0 (`nv`, `bkl`, `vasc`, `df`) y clase 1 (`mel`, `bcc`, `akiec`). La clase 1 es una definición operacional que reúne etiquetas HAM10000; `akiec` combina queratosis actínica y carcinoma intraepitelial. No es una clase clínica homogénea ni un diagnóstico individual. El mapeo requiere justificación y supervisión clínica antes de atribuirle significado clínico [protocolo](docs/methodology/experimental_protocol.md). `--task multiclass` mantiene disponible el uso directo de las siete etiquetas. HAM10000 contiene varias imágenes para algunas lesiones y procede de dos centros/fuentes; dividir por lesión evita fuga entre particiones, pero no elimina sesgos de adquisición ni demuestra generalización externa [referencias](docs/references/README.md).

## Estado de implementación

- **Existente y reutilizado:** paquete modular, baseline ABCD + GLCM, `SGDClassifier(loss="log_loss")`, MLP, CNN end-to-end, simulador de clientes, agregación lineal/MLP y reporting.
- **En esta evolución:** extractores handcrafted/deep/fusion, cachés con manifiesto, recuperación de `lesion_id`, particiones agrupadas y primer runner de comparación logística.
- **Optimizador:** se persiste el reloj `t_` de SGD y se propaga al agregar clientes, porque `learning_rate="optimal"` depende de ese estado. La semántica de la aproximación está documentada y probada.
- **Resultados existentes:** se conservan como históricos. La comparación binaria usó 6.423 imágenes seed y 530 pool pese a solicitar `seed_size=500`, por un error de asignación en el split; además, la caché handcrafted carece de manifiesto y causas de exclusión. No son resultados definitivos de la configuración prevista. El subconjunto balanceado también es preliminar e histórico.
- **Fases posteriores:** SVM RBF y MLP en comparación centralizada; separación real de servidor y clientes; confirmación clínica diferida; pocos ejemplos por paciente; sesgo de adquisición de etiquetas; comunicación asíncrona; secure aggregation y privacidad diferencial calibrada.

## Estructura

```text
src/federated_skin/  Código modular de datos, visión, modelos y federación
experiments/         Puntos de entrada reproducibles
tests/               Pruebas sintéticas y de compatibilidad
docs/methodology/    Decisiones y protocolo experimental
docs/references/     Bibliografía anotada y BibTeX
docs/results/        Plantillas para resultados verificados
environment.yml     Entorno Conda fijado
```

## Instalación y ejecución

Desde la raíz del repositorio:

```bash
conda env create -f environment.yml
conda activate federated-skin-lesion
conda run -n federated-skin-lesion python -m pytest -q
```

El runner `experiments/run_logistic_extractor_comparison.py` ejecuta la comparación completa y puede crear características si no encuentra cachés compatibles. No lo uses como comprobación de instalación ni repitas la corrida histórica sin acordar primero un protocolo/versionado. Si Paula inicia una nueva experimentación, el runner requiere HAM10000 local en `data/raw/ham10000/`, con `HAM10000_metadata.csv` e imágenes en `dataset/`. Por defecto compara la tarea binaria; `--binary-label-map` cambia el mapeo y `--task multiclass` selecciona la extensión de siete clases. Las imágenes, pesos grandes y artefactos generados no se deben añadir al repositorio. La primera ejecución deep puede descargar pesos públicos de Torchvision.

## Primeros pasos para Paula

1. Clona el repositorio y cambia a `feature/modular-feature-extraction`. Confirma la rama antes de editar o generar artefactos.
2. Prepara y usa el entorno especificado; ejecuta las pruebas desde ese entorno:

   ```bash
   conda env create -f environment.yml
   conda run -n federated-skin-lesion python -m pytest -q
   ```

   Si el entorno ya existe, no vuelvas a crearlo: ejecuta únicamente `conda run -n federated-skin-lesion python -m pytest -q` para esta verificación.

3. Coloca HAM10000 de forma local bajo `data/raw/ham10000/`: `HAM10000_metadata.csv` y las imágenes dentro de `dataset/`. Estos datos no se versionan. Las características reutilizables y los reportes generados viven bajo `data/processed/` y `data/artifacts/`, también ignorados por Git. Comprueba primero si recibiste cachés compatibles; generar deep/fusion desde imágenes puede ser costoso.
4. Lee [métodos](docs/methodology/classification_methods.md), [extractores](docs/methodology/feature_extractors.md), [clasificadores](docs/methodology/classifier_selection.md), [protocolo](docs/methodology/experimental_protocol.md) y [privacidad](docs/methodology/federated_architecture.md) antes de interpretar una partición o métrica.
5. Trata los reportes actuales como históricos: fueron afectados por la inversión de seed/pool y por la procedencia no trazable de la caché handcrafted. El runner de comparación completa es un experimento, no una prueba de instalación; no lo ejecutes para comprobar que el entorno funciona.
6. Usa [la hoja de ruta](docs/roadmap.md) para separar los objetivos de la plataforma de las extensiones posibles del TFG y acuerda una pregunta experimental acotada con la dirección académica.

## Documentación

- [Métodos de clasificación](docs/methodology/classification_methods.md)
- [Extractores de características](docs/methodology/feature_extractors.md)
- [Validación de subconjunto HAM10000](docs/results/ham10000_subset_validation.md)
- [Selección de clasificadores](docs/methodology/classifier_selection.md)
- [Protocolo experimental](docs/methodology/experimental_protocol.md)
- [Mapeo experimental binario](configs/ham10000_binary_label_map.json)
- [Arquitectura federada y privacidad](docs/methodology/federated_architecture.md)
- [Hoja de ruta](docs/roadmap.md)
- [Referencias anotadas](docs/references/README.md) y [BibTeX](docs/references/references.bib)
- Resultados: [primera comparación binaria](docs/results/binary_logistic_comparison.md), [centralizados](docs/results/centralized_baseline.md), [federados](docs/results/federated_baseline.md) y [validación preliminar de subconjunto](docs/results/ham10000_subset_validation.md)

El proyecto reconoce trabajos previos de clasificación y aprendizaje federado en lesiones cutáneas; la contribución del TFG se evalúa como diseño e implementación incremental de una arquitectura experimental, no como prioridad científica por aplicar FL a este dominio.

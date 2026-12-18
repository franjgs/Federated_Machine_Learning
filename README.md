# Aprendizaje federado y Edge Computing aplicado a la clasificación de lesiones cutáneas

La aportación del proyecto es diseñar, implementar y evaluar un protocolo hospital-edge de aprendizaje federado en el que las actualizaciones locales realimentan el clasificador a partir de etiquetas confirmadas por profesionales sanitarios. El modelo hospitalario y los datos de los usuarios están sujetos a requisitos de privacidad. **HAM10000 es el caso de estudio experimental**; la plataforma actual es una simulación, no un sistema clínico validado.

## Acceso rápido

- [Referencias fundamentales](docs/references/README.md#referencias-fundamentales): marco introductorio y las tres representaciones.
- [Experimento de referencia reproducible](docs/results/reference_experiment/README.md): configuración, métricas y límites de una ejecución.
- [Comparación configurable de backbones y clasificadores](docs/results/configurable_backbones_classifiers.md): adaptación binaria del protocolo híbrido de Sonune et al.
- [Clientes edge persistentes](docs/methodology/persistent_edge_clients.md): simulación reproducible de un nodo por lesión y evaluación hospital-edge.
- [Hoja de ruta del desarrollo](docs/roadmap.md): estado y siguientes líneas de trabajo.

## 1. Objetivos del proyecto

- Diseñar, implementar y evaluar un protocolo hospital-edge de clasificación de lesiones cutáneas con aprendizaje federado.
- Mejorar progresivamente el clasificador hospitalario con actualizaciones locales realimentadas por etiquetas confirmadas por profesionales.
- Investigar la protección del modelo hospitalario y de las imágenes, características y etiquetas privadas de los usuarios.
- Mantener una plataforma reproducible para comparar representaciones y estrategias de entrenamiento.

## 2. Arquitectura del sistema

![Arquitectura objetivo del sistema hospital-edge](docs/figures/system_architecture.png)

La figura muestra la arquitectura objetivo: mantener imágenes, características y etiquetas confirmadas en el edge, y devolver actualizaciones protegidas. La implementación actual solo simula clientes y agregación en un proceso Python; aún no implementa nodos aislados, transporte hospital-edge, agregación segura ni garantías formales de privacidad. Los [requisitos pendientes](docs/methodology/federated_architecture.md) incluyen proteger los datos del hospital y su modelo frente a los nodos edge.

## 3. Metodología de Machine Learning

El diseño separa la representación de la imagen del clasificador y de la infraestructura federada. El protocolo binario usa ABCD + GLCM, un backbone CNN preentrenado y la fusión de ambas representaciones:

| Extractor | Características | Parámetros de regresión logística binaria |
|---|---:|---:|
| ABCD + GLCM | 11 | 12 |
| ResNet18 (predeterminado) | 512 | 513 |
| DenseNet201 | 1920 | 1921 |
| Fusion | 11 + dimensión CNN | 12 + dimensión CNN |

El número de parámetros incluye los coeficientes y el término independiente del clasificador binario. El extractor permanece fijo; únicamente se entrena y federa el clasificador. Las dimensiones de deep y fusion se derivan de las características efectivamente generadas.

Las particiones experimentales se agrupan por `lesion_id`. El clasificador `logistic_sgd` mantiene los cuatro escenarios federados; `logistic_lbfgs` y `svm_rbf`, con parámetros iniciales de Sonune et al. (2026), se comparan solo en escenarios centralizados. No se simula su federación con el agregador lineal. La [guía de ejecución](docs/methodology/configurable_backbones_classifiers.md) detalla parámetros, cachés y comandos.

## 4. Estado actual de la implementación

**Disponible:** extractores modulares handcrafted, deep y fusion; clasificador lineal incremental; simuladores de clientes temporales y persistentes; agregación ponderada por número de muestras; particiones agrupadas por lesión; y runner de comparación.

**Pendiente de investigación y desarrollo:** evaluar y seleccionar clasificadores; evaluar el aprendizaje federado; investigar protecciones para el modelo y los datos privados; y evolucionar hacia procesos y nodos hospital-edge distribuidos.

El [experimento de referencia reproducible](docs/results/reference_experiment/README.md) ofrece una ejecución corregida y acotada para verificar la plataforma. Los resultados anteriores se conservan como históricos: están afectados por el error de asignación seed/pool y por una caché handcrafted sin procedencia detallada; véase el [informe histórico](docs/results/binary_logistic_comparison.md).

## 5. Primeros pasos

Desde la raíz del repositorio:

```bash
conda env create -f environment.yml
conda run -n federated-skin-lesion python -m pytest -q
```

Si el entorno Conda ya existe, omite su creación. HAM10000 debe colocarse localmente en `data/raw/ham10000/`, con `HAM10000_metadata.csv` e imágenes dentro de `dataset/`. Los datos, cachés y artefactos generados no se versionan. El runner completo puede extraer características si no encuentra cachés compatibles; revisa antes el [protocolo experimental](docs/methodology/experimental_protocol.md).

## 6. Hoja de ruta del desarrollo

![Hoja de ruta conceptual del desarrollo](docs/figures/development_roadmap.png)

### A. Plataforma disponible

- Extractores modulares ABCD + GLCM, ResNet18 y fusion.
- Regresión logística binaria como clasificador inicial de referencia.
- Simulación federada de clientes y agregación en un proceso.
- Protocolo experimental con particiones agrupadas por lesión.

### B. Líneas fundamentales de investigación y desarrollo

- Evaluación y selección de clasificadores.
- Evaluación del aprendizaje federado y sus escenarios.
- Protección del modelo hospitalario y de los datos privados de los usuarios.
- Evolución de la simulación hacia una arquitectura distribuida hospital-edge.

### C. Extensiones opcionales

- Clasificación multiclase de las etiquetas HAM10000.
- Otros extractores de características.
- CNN end-to-end.
- Estrategias avanzadas de agregación.

La [hoja de ruta detallada](docs/roadmap.md) y los documentos técnicos describen alcance, requisitos y problemas abiertos.

## 7. Referencias y documentación complementaria

### Referencias fundamentales

- **Introducción general:** Adegun y Viriri (2021), *[Deep learning techniques for skin lesion analysis and melanoma cancer detection: a survey of state-of-the-art](https://doi.org/10.1007/s10462-020-09865-y)*. Orienta sobre las familias de métodos; la bibliografía anotada señala las secciones recomendadas y el acceso de la Biblioteca UC3M.
- **Handcrafted:** Khreis et al. (2026), preprint, *[A Machine Vision Approach to Preliminary Skin Lesion Assessments](https://arxiv.org/abs/2601.15539)*. Características manuales inspiradas en ABCD.
- **Deep feature extraction:** Usama et al. (2022), *[Multi-Class Skin Lesions Classification Using Deep Features](https://doi.org/10.3390/s22218311)*. Extracción de activaciones CNN y clasificación posterior.
- **Feature fusion:** Almaraz-Damian et al. (2020), *[Melanoma and Nevus Skin Lesion Classification Using Handcraft and Deep Learning Feature Fusion via Mutual Information Measures](https://doi.org/10.3390/e22040484)*. Fusión de descriptores manuales y profundos; el artículo usa selección por información mutua, mientras que aquí se concatenan los vectores.
- **Comparación de clasificadores:** Sonune et al. (2026), *[Interpretable Skin Cancer Identification Using a Hybrid Deep Learning and XAI Framework on HAM10000](https://doi.org/10.3390/bioengineering13060677)*. Su Tabla 2 ofrece puntos de partida para una comparación centralizada; el estudio es multiclase (siete clases) y SVM RBF no es agregable directamente por el mecanismo federado actual.

Las demás referencias y las notas de lectura están en [bibliografía complementaria](docs/references/README.md#bibliografía-complementaria) y [BibTeX](docs/references/references.bib).

### Documentación técnica

- [Métodos de clasificación](docs/methodology/classification_methods.md)
- [Extractores y cachés](docs/methodology/feature_extractors.md)
- [Clasificadores e hiperparámetros](docs/methodology/classifier_selection.md)
- [Backbones y clasificadores configurables](docs/methodology/configurable_backbones_classifiers.md)
- [Configuración del experimento de referencia](docs/methodology/experiment_configuration.md)
- [Protocolo experimental](docs/methodology/experimental_protocol.md)
- [Arquitectura federada y privacidad](docs/methodology/federated_architecture.md)
- [Resultados históricos y preliminares](docs/results/README.md)

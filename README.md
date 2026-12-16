# Aprendizaje federado y Edge Computing aplicado a la clasificación de lesiones cutáneas

Este proyecto desarrolla una arquitectura en la que un hospital distribuye un clasificador a nodos edge. Allí se analizan imágenes, se realiza una clasificación preliminar y profesionales sanitarios confirman las etiquetas. Las actualizaciones locales permiten mejorar progresivamente el modelo global. La privacidad del modelo hospitalario y de los datos de los usuarios es un objetivo fundamental. **HAM10000 es el caso de estudio experimental**; la plataforma no es un sistema clínico validado.

## 1. Objetivos del proyecto

- Desarrollar una arquitectura modular para clasificación de lesiones cutáneas en Edge Computing.
- Estudiar cómo mejorar un clasificador global mediante actualizaciones locales basadas en etiquetas confirmadas por profesionales.
- Investigar la protección tanto del modelo hospitalario como de las imágenes, características y etiquetas privadas de los usuarios.
- Mantener una plataforma reproducible para comparar representaciones y estrategias de entrenamiento.

## 2. Arquitectura del sistema

![Arquitectura objetivo del sistema hospital-edge](docs/figures/system_architecture.png)

La figura muestra la arquitectura objetivo: mantener imágenes, características y etiquetas confirmadas en el edge, y devolver actualizaciones protegidas. La implementación actual solo simula clientes y agregación en un proceso Python; aún no implementa nodos aislados, transporte hospital-edge, agregación segura ni garantías formales de privacidad. Los [requisitos pendientes](docs/methodology/federated_architecture.md) incluyen proteger los datos del hospital y su modelo frente a los nodos edge.

## 3. Metodología de Machine Learning

El diseño separa la representación de la imagen del clasificador y de la infraestructura federada. La comparación inicial usa regresión logística binaria sobre tres extractores:

| Extractor | Características | Parámetros de regresión logística binaria |
|---|---:|---:|
| ABCD + GLCM | 11 | 12 |
| ResNet18 | 512 | 513 |
| Fusion | 523 | 524 |

El número de parámetros incluye los coeficientes y el término independiente del clasificador binario. El extractor permanece fijo; únicamente se entrena y federa el clasificador. Las dimensiones de deep y fusion se derivan de las características efectivamente generadas.

Referencias principales para las tres representaciones:

- **Handcrafted:** Khreis et al. (2026), preprint, *[A Machine Vision Approach to Preliminary Skin Lesion Assessments](https://arxiv.org/abs/2601.15539)*. Presenta características manuales inspiradas en ABCD y las compara con clasificadores ML.
- **Deep feature extraction:** Usama et al. (2022), *[Multi-Class Skin Lesions Classification Using Deep Features](https://doi.org/10.3390/s22218311)*. Estudia extracción de activaciones CNN y clasificación posterior.
- **Feature fusion:** Almaraz-Damian et al. (2020), *[Melanoma and Nevus Skin Lesion Classification Using Handcraft and Deep Learning Feature Fusion via Mutual Information Measures](https://doi.org/10.3390/e22040484)*. Combina descriptores manuales y profundos; su fusión por información mutua difiere de la concatenación de esta plataforma.

Las particiones experimentales se agrupan por `lesion_id`. El detalle del clasificador, protocolo y límites de las referencias está en la [documentación metodológica](docs/methodology/README.md) y la [bibliografía anotada](docs/references/README.md).

## 4. Estado actual de la implementación

**Disponible:** extractores modulares handcrafted, deep y fusion; clasificador lineal incremental; simulación de clientes; agregación ponderada; particiones agrupadas por lesión; y runner de comparación.

**Pendiente de investigación y desarrollo:** evaluar y seleccionar clasificadores; evaluar el aprendizaje federado; investigar protecciones para el modelo y los datos privados; y evolucionar hacia procesos y nodos hospital-edge distribuidos.

Los resultados guardados son históricos: la comparación binaria asignó al seed 6.423 imágenes y al pool 530 aunque solicitó `seed_size=500`, y reutilizó una caché handcrafted sin procedencia detallada. No representan la configuración prevista ni son resultados definitivos. Véase el [informe histórico](docs/results/binary_logistic_comparison.md).

## 5. Primeros pasos

Desde la raíz del repositorio:

```bash
conda env create -f environment.yml
conda run -n federated-skin-lesion python -m pytest -q
```

Si el entorno Conda ya existe, omite su creación. HAM10000 debe colocarse localmente en `data/raw/ham10000/`, con `HAM10000_metadata.csv` e imágenes dentro de `dataset/`. Los datos, cachés y artefactos generados no se versionan. El runner completo puede extraer características si no encuentra cachés compatibles; revisa antes el [protocolo experimental](docs/methodology/experimental_protocol.md).

## 6. Hoja de ruta del desarrollo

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

Las tres referencias principales se presentan en la sección de metodología. El resto de referencias está en [bibliografía anotada](docs/references/README.md) y [BibTeX](docs/references/references.bib).

- [Métodos de clasificación](docs/methodology/classification_methods.md)
- [Extractores y cachés](docs/methodology/feature_extractors.md)
- [Clasificadores e hiperparámetros](docs/methodology/classifier_selection.md)
- [Protocolo experimental](docs/methodology/experimental_protocol.md)
- [Arquitectura federada y privacidad](docs/methodology/federated_architecture.md)
- [Resultados históricos y preliminares](docs/results/README.md)

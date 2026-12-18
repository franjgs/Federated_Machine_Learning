# Aprendizaje federado y Edge Computing para lesiones cutáneas

Protocolo hospital-edge para clasificación asistida de lesiones cutáneas,
con aprendizaje federado y **doble privacidad** como objetivos de diseño. Un
dermatólogo independiente confirma las etiquetas clínicas y sus confirmaciones
realimentan las actualizaciones locales. La implementación actual es un banco
de pruebas experimental offline sobre HAM10000, no un sistema clínico ni un
despliegue distribuido.

[Metodología](docs/methodology/README.md) ·
[Resultados](docs/results/README.md) ·
[Hoja de ruta](docs/roadmap.md) ·
[Referencias](docs/references/README.md)

## 1. Motivación y objetivos

Los datos biomédicos son sensibles y suelen generarse en distintos centros y
dispositivos. Centralizar todas las imágenes para entrenar un modelo puede ser
difícil, por lo que este proyecto estudia una alternativa: entrenar un modelo
inicial en el hospital y simular actualizaciones locales desde nodos edge.

El protocolo sitúa al hospital como coordinador del modelo global y al edge
como lugar de conservación de imágenes y datos del paciente. Un dermatólogo
independiente revisa la clasificación preliminar y confirma la etiqueta que
puede alimentar el aprendizaje local. El código disponible es la base
experimental para estudiar este protocolo; todavía no implementa dicho flujo
clínico ni la comunicación entre nodos.

## 2. Arquitectura del sistema y doble privacidad

![Arquitectura conceptual hospital-edge: simulación disponible; comunicación y privacidad pendientes](docs/figures/system_architecture.png)

El protocolo separa el nodo hospitalario —que prepara el modelo global y
agrega actualizaciones— de los nodos edge, que conservan las imágenes,
características y etiquetas del paciente. Un dermatólogo independiente
confirma la etiqueta clínica antes de que pueda usarse en una actualización
local. El diagrama representa este protocolo objetivo; el código actual solo
simula clientes y agregación en un proceso Python. La confirmación clínica y
la independencia del dermatólogo no están implementadas.

La investigación plantea dos direcciones de privacidad: proteger los datos y
las actualizaciones de los pacientes frente al hospital, y proteger el modelo
y los datos propios del hospital frente a los nodos edge. **Actualmente no
están implementados** nodos aislados, comunicación distribuida, agregación
segura ni garantías formales de privacidad. El ruido gaussiano disponible en
módulos heredados tampoco se usa como protección en los experimentos de
referencia. La leyenda «actualizaciones protegidas» de la infografía describe
el objetivo, no una capacidad implementada; tampoco identifica al dermatólogo
como independiente. Consulta los [requisitos y límites de privacidad](docs/methodology/federated_architecture.md).

La arquitectura modular desacopla datos, extracción de características,
clasificación, simulación y reporting. Las características se guardan en
cachés, lo que permite comparar escenarios sin repetir el procesamiento de
imagen y facilita sustituir extractores o estrategias de entrenamiento.

## 3. Metodología de Machine Learning

El protocolo de referencia agrupa `nv`, `bkl`, `vasc` y `df` en la clase 0;
`mel`, `bcc` y `akiec` forman la clase 1. Es una definición experimental, no
una categoría clínica homogénea. Usa particiones versionadas agrupadas por
`lesion_id` y mantiene el test separado (9.928 imágenes en total: 486 seed,
6.467 pool, 989 validación y 1.986 test).
El pipeline permite cuatro representaciones/configuraciones:

| Representación | Dimensión actual | Descripción |
|---|---:|---|
| ABCD + GLCM | 11 | Descriptores visuales y de textura |
| ResNet18 | 512 | Activaciones de una CNN preentrenada y congelada |
| DenseNet201 | 1.920 | Activaciones de una CNN preentrenada y congelada |
| Fusión | 523 (ResNet18) / 1.931 (DenseNet201) | Concatenación de ABCD + GLCM y características profundas |

El clasificador federado de referencia es regresión logística incremental
SGD. Se comparan cuatro escenarios: hospital inicial, federado, centralizado
con las mismas muestras únicas vistas por clientes y centralizado con todo
el entrenamiento. También existen comparaciones centralizadas con L-BFGS y
SVM RBF.

El simulador ofrece clientes temporales para conservar el protocolo histórico
y clientes edge persistentes. En el modo persistente, un `lesion_id` representa
un nodo con identidad estable; como HAM10000 no identifica inequívocamente
pacientes, el experimento **simula un paciente por lesión**. La selección de
nodos persistentes no consulta las etiquetas. Detalles en la
[metodología de clientes persistentes](docs/methodology/persistent_edge_clients.md).

## 4. Resultados experimentales

El experimento actual de clientes persistentes evalúa en el test fijo de 1.986
imágenes, con umbral 0,5. Los cuatro escenarios aíslan preguntas distintas:

| Escenario | Datos de entrenamiento | Qué permite evaluar |
|---|---:|---|
| Hospital inicial | 486 imágenes | Línea base hospitalaria antes de recibir actualizaciones edge. |
| Federado | 486 iniciales + 138 imágenes adicionales distintas; 10 rondas y 10 clientes por ronda | Frente al hospital inicial, mide el cambio tras las actualizaciones locales agregadas, manteniendo el test fijo. Las 138 imágenes son la unión única; cada cliente usa todas las imágenes de su lesión y puede repetir entre rondas. |
| Centralizado equivalente | 624 imágenes (486 + las mismas 138) | Frente al federado, mantiene idénticas muestras y compara el procedimiento de entrenamiento federado con el centralizado; no atribuye diferencias a tener más datos. |
| Centralizado completo | 6.953 imágenes | Referencia con todo el conjunto de entrenamiento; muestra el efecto de disponer de más datos, por lo que no es una comparación de igual presupuesto con el federado. |

El siguiente gráfico compara balanced accuracy por representación y escenario;
las figuras equivalentes de ROC-AUC y Macro-F1 usan el mismo orden y paleta:

![Balanced accuracy de test por representación y escenario en el experimento con clientes persistentes](docs/results/persistent_clients_experiment/balanced_accuracy.png)

| Representación | Balanced accuracy federada | ROC-AUC federada |
|---|---:|---:|
| ABCD + GLCM | 0,575 | 0,589 |
| ResNet18 | 0,669 | 0,829 |
| Fusión | 0,682 | 0,838 |

Son resultados de una partición fija, no estimaciones de variabilidad ni
rendimiento clínico. Las tablas completas, curvas, calendario reproducible y
estimación de comunicación están en el
[informe del experimento persistente](docs/results/persistent_clients_experiment/README.md).
También se conservan el [experimento de referencia](docs/results/reference_experiment/README.md)
y la [comparación de backbones y clasificadores](docs/results/configurable_backbones_classifiers.md).
Las figuras comparativas se regeneran desde sus CSV, sin entrenar ni extraer
características, mediante `python experiments/regenerate_scenario_figures.py`.

## 5. Estado del desarrollo y hoja de ruta

![Hoja de ruta conceptual: plataforma disponible, investigación y desarrollo pendientes y extensiones opcionales](docs/figures/development_roadmap.png)

La infografía aún indica tres extractores y no recoge los clientes persistentes.
La tabla siguiente refleja el estado actual; ambas láminas son resúmenes
conceptuales, no inventarios exhaustivos.

| Implementado | Pendiente de investigación y desarrollo |
|---|---|
| HAM10000, particiones agrupadas por lesión y cachés trazables | Validación en otras cohortes y variabilidad entre semillas |
| Extractores ABCD + GLCM, ResNet18, DenseNet201 y fusión con ambos backbones | Evaluación federada más amplia y selección de modelos |
| Regresión logística binaria y escenarios centralizados de referencia | Procesos, transporte y nodos hospital-edge realmente distribuidos |
| Simulación de clientes temporales y persistentes en un proceso | Protección del modelo hospitalario y de los datos de pacientes |
| Particiones, cachés, métricas y calendarios reproducibles | Flujo clínico de confirmación por dermatólogo independiente |
| Pruebas y artefactos experimentales versionados | Evaluación de TEE, cifrado homomórfico, agregación criptográfica segura y privacidad diferencial |

La privacidad y el despliegue hospital-edge son objetivos de investigación,
no capacidades disponibles. La [hoja de ruta detallada](docs/roadmap.md)
describe las líneas de trabajo y sus límites.

## 6. Documentación, instalación y referencias

### Instalación y pruebas

Se requiere Python y el entorno Conda del proyecto. HAM10000 debe estar en
`data/raw/ham10000/`, con `HAM10000_metadata.csv` e imágenes en `dataset/`.
Los datos, cachés y artefactos no se incluyen en el repositorio.

```bash
conda env create -f environment.yml
conda run -n federated-skin-lesion python -m pytest -q
```

Antes de ejecutar un experimento, revisa sus comandos y cachés requeridas en
su documentación para evitar extracciones innecesarias.

### Guías y experimentos

- [Clientes edge persistentes: diseño y reproducción](docs/methodology/persistent_edge_clients.md)
- [Resultados con clientes persistentes](docs/results/persistent_clients_experiment/README.md)
- [Experimento de referencia reproducible](docs/results/reference_experiment/README.md)
- [Backbones y clasificadores configurables](docs/results/configurable_backbones_classifiers.md)
- [Protocolo experimental y particiones](docs/methodology/experimental_protocol.md)
- [Extractores y cachés](docs/methodology/feature_extractors.md)
- [Métodos y clasificadores](docs/methodology/classification_methods.md)
- [Arquitectura federada y privacidad](docs/methodology/federated_architecture.md)

### Referencias fundamentales

- **Visión general:** Adegun y Viriri (2021), [survey de análisis de lesiones cutáneas](https://doi.org/10.1007/s10462-020-09865-y).
- **Características handcrafted:** Khreis et al. (2026), [A Machine Vision Approach to Preliminary Skin Lesion Assessments](https://arxiv.org/abs/2601.15539).
- **Características profundas:** Usama et al. (2022), [Multi-Class Skin Lesions Classification Using Deep Features](https://doi.org/10.3390/s22218311).
- **Fusión de características:** Almaraz-Damian et al. (2020), [Handcraft and Deep Learning Feature Fusion](https://doi.org/10.3390/e22040484).
- **Clasificadores:** Sonune et al. (2026), [Hybrid Deep Learning and XAI Framework on HAM10000](https://doi.org/10.3390/bioengineering13060677). Su estudio es multiclase y sus resultados no son directamente comparables con el protocolo binario del proyecto.

La bibliografía anotada y el resto de referencias están en
[`docs/references/`](docs/references/README.md).

### Privacidad y seguridad

- **Agregación segura:** Bonawitz et al. (2017), [protocolo práctico para aprendizaje federado](https://doi.org/10.1145/3133956.3133982); oculta aportaciones individuales bajo supuestos definidos, pero no sustituye privacidad diferencial.
- **Panorama de aprendizaje federado:** Kairouz et al. (2021), [avances y problemas abiertos](https://doi.org/10.1561/2200000083), incluidas las dimensiones de privacidad y seguridad.
- **Privacidad diferencial:** Tramèr y Boneh (2021), [aprendizaje privado, características y cantidad de datos](https://openreview.net/forum?id=YTWGvpFOQD); analiza el coste de utilidad y no implementa un protocolo federado.
- **Cómputo multipartito seguro:** Mohassel y Zhang (2017), [SecureML](https://doi.org/10.1109/SP.2017.12), con protocolos MPC en un modelo de dos servidores no coludidos.

Estas referencias fundamentan líneas futuras; ninguna de estas protecciones se
presenta como implementada en la plataforma.

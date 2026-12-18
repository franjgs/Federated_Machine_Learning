# Bibliografía anotada

Las cinco referencias fundamentales introducen el área y las representaciones
del proyecto. El resto ofrece contexto sobre datos, evaluación, federación y
privacidad. Las métricas de artículos con datasets y particiones diferentes no
son directamente comparables con este experimento.

## Referencias fundamentales

### Adegun y Viriri (2021): introducción general

Adegun, A. A. y Viriri, S. *Deep learning techniques for skin lesion analysis
and melanoma cancer detection: a survey of state-of-the-art*. **Artificial
Intelligence Review**, 54, 811–841 (2021).

- **Utilidad:** visión panorámica de la investigación sobre lesiones cutáneas y
  punto de entrada para distinguir etapas y familias de métodos.
- **Lectura recomendada:** consultar la sección **3.3.1** y revisar la **Tabla
  2** como síntesis comparativa. Al leerla, registrar el método, el dataset, las
  métricas y el protocolo que correspondan a cada estudio; no trasladar sus
  valores al baseline de este repositorio.
- **Límite:** es un survey, no una evaluación de esta arquitectura ni una
  configuración experimental única.
- **Artículo:** [Springer, página del artículo y DOI](https://doi.org/10.1007/s10462-020-09865-y).
- **Acceso UC3M:** [Recursos electrónicos de la Biblioteca UC3M](https://www.uc3m.es/biblioteca/recursos-electronicos) y [Bases de datos A–Z](https://uc3m.libguides.com/az/databases). Los recursos suscritos requieren identificación institucional; el acceso remoto puede requerir la VPN UC3M.

### Khreis et al. (2026): handcrafted — **preprint**

*A Machine Vision Approach to Preliminary Skin Lesion Assessments*.

- **Utilidad:** motivar una representación manual inspirada en ABCD junto con
  clasificadores convencionales.
- **Métodos descritos:** cinco variables ABCD/TDS en 1.000 imágenes HAM10000;
  compara regresión logística, Random Forest y SVM, y también modelos de imagen
  (EfficientNet-B0 transferida y una CNN propia de tres capas).
- **Parámetros:** la ficha/abstract consultados no especifican `C`, `gamma`, los
  parámetros de Random Forest, ni épocas o tasa de aprendizaje para las CNN.
  No completar esos valores por inferencia; consultar el PDF si se necesitan.
- **Límites:** preprint no revisado por pares, subconjunto y protocolo propios;
  no equivale a la cohorte completa ni a las particiones por lesión del
  proyecto.
- **Preprint:** [arXiv:2601.15539](https://arxiv.org/abs/2601.15539).

### Usama, Naeem y Mirza (2022): extracción de deep features

*Multi-Class Skin Lesions Classification Using Deep Features*.

- **Secciones:** §3, arquitectura propuesta; §4, experimentos y resultados;
  §5, discusión.
- **Métodos:** extracción y selección de características profundas con
  Darknet53/InceptionV3 y Moth-Flame Optimization. Compara SVM lineal, cúbica y
  cuadrática; discriminante lineal; KNN fine/medium/coarse; ensemble subspace
  discriminant y ensemble subspace KNN.
- **Parámetros disponibles:** §4.1 informa validación 10-fold, división 50/50
  descrita para train/test, tasa `0.001` y minibatch 8 para entrenamiento CNN.
  Estos no son parámetros `C`/`gamma` de SVM. No inferir rangos no reportados.
- **Límites:** augmentación/selección y protocolo propios; no son los mismos
  splits agrupados por `lesion_id` ni una comparación directa con features
  congeladas.
- **Artículo:** [Sensors, DOI](https://doi.org/10.3390/s22218311) · [texto completo en PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9658979/).

### Almaraz-Damian et al. (2020): fusión handcrafted + deep

*Melanoma and Nevus Skin Lesion Classification Using Handcraft and Deep
Learning Feature Fusion via Mutual Information Measures*.

- **Secciones:** *Materials and Methods* (descriptores ABCD, extracción deep y
  fusión por información mutua) y *Results and Discussion* (configuración,
  métricas y comparación de clasificadores).
- **Métodos:** fusión/selección con medidas de información mutua; compara
  regresión logística, SVM lineal y RBF y Relevant Vector Machine.
- También evalúa activaciones de distintas CNN preentrenadas, entre ellas
  VGG16/19, ResNet50, InceptionV3 y MobileNet.
- **Parámetros:** reporta un umbral de selección basado en media de MI, pero las
  secciones consultadas no especifican una rejilla completa comparable de
  `C`/`gamma` para SVM. No atribuirles valores supuestos.
- **Límites:** clasificación melanoma/nevus y pipeline segmentado propios. La
  fusión por MI del artículo es distinta de la concatenación de vectores que
  usa este repositorio.
- **Artículo:** [Entropy, DOI](https://doi.org/10.3390/e22040484) · [texto completo en PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7516968/).

### Sonune et al. (2026): clasificadores híbridos y XAI

*Interpretable Skin Cancer Identification Using a Hybrid Deep Learning and XAI
Framework on HAM10000*.

- **Estudia:** clasificación multiclase de siete etiquetas HAM10000 con
  embeddings de tres CNN congeladas y seis clasificadores clásicos; aplica
  validación cruzada estratificada y análisis XAI.
- **Tabla 2:** Logistic Regression (L2, `C=1`, `lbfgs`, `max_iter=1000`), SVM
  lineal (`C=1`, `probability=True`), SVM RBF (`C=1`, `gamma='scale'`,
  `probability=True`), Random Forest (100 árboles, Gini, `max_depth=None`) y
  KNN (5 vecinos, distancia euclídea, `weights='distance'`).
- **Uso en este TFG:** hiperparámetros de partida para una comparación
  centralizada sobre una representación común, no valores óptimos asumidos
  para nuestro protocolo. El artículo usa siete clases y el escenario principal
  actual es binario.
- **Compatibilidad federada:** SVM RBF no encaja directamente en el agregador
  actual, que combina coeficientes e intercepto de un clasificador lineal
  incremental; su estado de kernel no se agrega mediante ese mecanismo.
- **Artículo:** [Bioengineering 13(6), 677, DOI](https://doi.org/10.3390/bioengineering13060677) · [PDF de acceso abierto, Tabla 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC13295699/pdf/#page=7) · [texto completo en PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13295699/).

## Bibliografía complementaria

### Datos y validez de la evaluación

#### Tschandl, Rosendahl y Kittler (2018): HAM10000

*The HAM10000 dataset, a large collection of multi-source dermatoscopic images
of common pigmented skin lesions*.

- **Consultar:** *Background & Summary*, *Methods*, *Data Records*, *Technical
  Validation* y *Usage Notes*; revisar etiquetas, fuentes y `lesion_id`.
- **Utilidad:** documentar el dataset y justificar particiones que mantengan
  juntas todas las imágenes de una lesión.
- **Parámetros reportados:** una CNN InceptionV3 de cribado para distinguir
  dermatoscopia de imágenes de vista general/close-up se entrenó 20 épocas con
  SGD, tasa inicial `0.0003`, decay gamma `0.1` en épocas 7 y 13 y batch 64.
  Son valores del filtro de calidad, no del clasificador final de lesiones.
- **Límites:** 10.015 imágenes de dos fuentes clínicas y varios años; ground
  truth de procedencia variable (53,3 % con confirmación patológica según el
  artículo), adquisición no universal y algunas lesiones con múltiples
  imágenes.
- **Artículo:** [Scientific Data, DOI](https://doi.org/10.1038/sdata.2018.161) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/).

#### Kassem et al. (2021): revisión sistemática

*Machine Learning and Deep Learning Methods for Skin Lesion Classification and
Diagnosis: A Systematic Review*.

- **Consultar:** métodos de búsqueda/selección, tablas de estudios y discusión
  de datasets pequeños, selección de imágenes y sesgos.
- **Utilidad:** motiva documentar desbalance, protocolo y límites de
  comparabilidad entre estudios.
- **Alcance de la revisión:** incluye 53 estudios de machine learning y 49 de
  deep learning; la selección y la calidad de evidencia son heterogéneas.
- **Límites:** síntesis de estudios heterogéneos; no define un clasificador ni
  valores comunes de hiperparámetros.
- **Artículo:** [Diagnostics, DOI](https://doi.org/10.3390/diagnostics11081390) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/34441324/).

#### Hasan et al. (2023): survey de segmentación y clasificación

*A survey, review, and future trends of skin lesion segmentation and
classification*.

- **Consultar:** datasets, preprocesamiento, segmentación, extracción de
  características, clasificación y evaluación.
- **Utilidad:** situar por separado las etapas de segmentación, representación
  y clasificación; resume 594 publicaciones de 2011–2022 (356 de segmentación
  y 238 de clasificación).
- **Límites:** las tendencias descritas no prueban qué configuración es mejor
  para HAM10000 o para este protocolo.
- **Artículo:** [Computers in Biology and Medicine, DOI](https://doi.org/10.1016/j.compbiomed.2023.106624).

### Aprendizaje federado

#### McMahan et al. (2017): FedAvg

*Communication-Efficient Learning of Deep Networks from Decentralized Data*.

- **Consultar:** algoritmo FedAvg, hipótesis sobre datos descentralizados y
  evaluación de comunicación.
- **Utilidad:** contexto para rondas locales y agregación ponderada.
- **Parámetros del algoritmo:** define variables como clientes participantes
  (`C`), épocas locales (`E`) y tamaño de minibatch (`B`); los valores cambian
  entre sus experimentos y no son defaults transferibles a sklearn SGD.
- **Límites:** evalúa redes profundas y no resuelve privacidad por sí solo; no
  es equivalente a la simulación lineal de este proyecto.
- **Artículo/PDF:** [PMLR](https://proceedings.mlr.press/v54/mcmahan17a.html).

#### Ma et al. (2025): aprendizaje asíncrono y focal para lesiones

*Asynchronous and focal federated learning for skin lesion classification
under local data scarcity and class imbalance*.

- **Consultar:** escasez/no-IID, método de actualizaciones asíncronas y focales,
  experimentos y limitaciones.
- **Métodos:** compara FedAvg, FedProx, FedNova y el método propuesto en un
  escenario de teledermatología de tres clases, con 1.268 registros repartidos
  entre 798 dispositivos.
- **Parámetros disponibles en el resumen:** 40 épocas globales para los
  resultados destacados; el resumen no da configuración completa ni
  hiperparámetros reproducibles.
- **Límites:** datos y tarea propios; resultados no se transfieren
  automáticamente al clasificador lineal de este repositorio.
- **Artículo:** [Computer Methods and Programs in Biomedicine, DOI](https://doi.org/10.1016/j.cmpb.2025.109073) · [registro institucional](https://hub.hku.hk/handle/10722/378758).

### Seguridad y privacidad

#### Zhu, Liu y Han (2019): Deep Leakage from Gradients

- **Consultar:** ataque de reconstrucción, supuestos, experimentos y defensas.
- **Utilidad:** muestra por qué las actualizaciones no deben considerarse
  anónimas por defecto.
- **Límites:** demuestra reconstrucción bajo condiciones determinadas, no que
  cada actualización de este proyecto revele los datos de la misma forma.
- **Artículo:** [NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/60a6c4002cc7b29142def8871531281a-Abstract.html).

#### Bonawitz et al. (2017): secure aggregation

*Practical Secure Aggregation for Privacy-Preserving Machine Learning*.

- **Consultar:** modelo de amenaza, protocolo, tolerancia a desconexiones y
  requisitos criptográficos.
- **Utilidad:** referencia para proteger contribuciones individuales durante
  la agregación.
- **Límites:** bajo sus supuestos, oculta contribuciones al servidor; no ofrece
  por sí solo privacidad diferencial ni protege automáticamente el modelo
  global enviado a clientes.
- **Artículo:** [ACM, DOI](https://doi.org/10.1145/3133956.3133982).

#### Kairouz et al. (2021): mapa de avances y problemas abiertos

*Advances and Open Problems in Federated Learning*.

- **Consultar:** los capítulos sobre eficiencia, heterogeneidad, privacidad,
  seguridad, equidad y problemas abiertos.
- **Utilidad:** sitúa secure aggregation y privacidad diferencial dentro de
  las distintas capas del aprendizaje federado y distingue sus objetivos.
- **Límites:** es una revisión amplia, no una garantía de privacidad ni un
  protocolo listo para desplegar.
- **Artículo:** [Foundations and Trends in Machine Learning, DOI](https://doi.org/10.1561/2200000083) · [arXiv](https://arxiv.org/abs/1912.04977).

#### Tramèr y Boneh (2021): utilidad de aprendizaje con privacidad diferencial

*Differentially Private Learning Needs Better Features (or Much More Data)*.

- **Consultar:** comparación de clasificadores lineales sobre características
  diseñadas y modelos profundos bajo presupuestos de privacidad diferencial.
- **Utilidad:** evidencia el coste de utilidad y el papel de las
  representaciones/preentrenamiento cuando se exige una garantía diferencial.
- **Límites:** no es un protocolo federado ni sus resultados miden directamente
  la utilidad de las representaciones HAM10000 de este repositorio.
- **Artículo:** [ICLR 2021, OpenReview](https://openreview.net/forum?id=YTWGvpFOQD) · [arXiv](https://arxiv.org/abs/2011.11660).

#### Mohassel y Zhang (2017): SecureML y cómputo multipartito

*SecureML: A System for Scalable Privacy-Preserving Machine Learning*.

- **Consultar:** protocolos de cómputo multipartito para regresión lineal y
  logística y redes neuronales, junto con el modelo de dos servidores.
- **Utilidad:** referencia de cómo computar sobre datos compartidos sin
  entregar los datos en claro a una sola parte.
- **Límites:** requiere dos servidores no coludidos y un modelo de amenaza
  distinto del simulador hospital-edge actual; no es una propiedad automática
  de federar.
- **Artículo:** [IEEE Symposium on Security and Privacy, DOI](https://doi.org/10.1109/SP.2017.12) · [PDF](https://web.eecs.umich.edu/~mosharaf/Readings/SecureML.pdf).

Para cada artículo, separar los valores que el propio trabajo informa de los
defaults de software, y anotar qué diferencias de dataset y protocolo impiden
una comparación directa con los resultados de esta plataforma.

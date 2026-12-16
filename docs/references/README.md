# Bibliografía anotada

Estas referencias justifican decisiones y describen antecedentes; el proyecto no reclama novedad por aplicar FL a lesiones cutáneas.

## Dataset

### Tschandl, Rosendahl y Kittler (2018), HAM10000 (`tschandl2018ham10000`)

- **Estudia:** colección de 10.015 imágenes dermatoscópicas multifuente y sus clases diagnósticas.
- **Leer:** descripción del conjunto, fuentes, múltiples imágenes asociadas a lesiones y limitaciones de adquisición. El artículo describe imágenes recopiladas durante años en dos fuentes clínicas; no es una cohorte multicéntrica representativa de la práctica global.
- **Decisión que ayuda a justificar:** usar `lesion_id` para que imágenes de una lesión no se filtren entre entrenamiento y test.
- **Límite:** no representa por sí solo todos los hospitales, dispositivos, tonos de piel ni flujos clínicos.
- **Artículo:** [Scientific Data, DOI](https://doi.org/10.1038/sdata.2018.161) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/).

## Métodos de clasificación

### Adegun y Viriri (2021), survey de deep learning (`adegun2021survey`)

- **Estudia:** métodos de aprendizaje profundo para análisis de lesiones y melanoma.
- **Leer:** taxonomía de tareas, datasets y redes; apartados sobre limitaciones de evaluación.
- **Decisión:** separar end-to-end de extracción de deep features.
- **Límite:** revisión de literatura hasta su fecha; no evalúa esta arquitectura ni su protocolo agrupado.
- **Artículo:** [Springer, DOI](https://doi.org/10.1007/s10462-020-09865-y).

### Kassem et al. (2021), systematic review (`kassem2021systematic`)

- **Estudia:** evidencia de sistemas de diagnóstico asistido, métodos ML y deep learning.
- **Leer:** criterios de comparación y retos de datasets pequeños, selección de imágenes y sesgo racial.
- **Decisión:** reportar protocolo, desbalance y límites de HAM10000, sin comparar métricas de estudios incompatibles como si fueran equivalentes.
- **Límite:** síntesis de estudios heterogéneos, con datasets y particiones distintos.
- **Artículo:** [Diagnostics, DOI](https://doi.org/10.3390/diagnostics11081390) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/34441324/).

### Hasan et al. (2023), survey de segmentación y clasificación (`hasan2023survey`)

- **Estudia:** 594 publicaciones sobre segmentación/clasificación entre 2011 y 2022.
- **Leer:** resumen de datasets, preprocesamiento, segmentación, características y métricas.
- **Decisión:** explicar el papel separado de segmentación, representación y clasificación.
- **Límite:** survey retrospectivo; las tendencias no prueban qué configuración es mejor para este TFG.
- **Artículo:** [Computers in Biology and Medicine, DOI](https://doi.org/10.1016/j.compbiomed.2023.106624).

### Khreis et al. (2026), *A Machine Vision Approach to Preliminary Skin Lesion Assessments* — **preprint** (`khreis2026machinevision`)

- **Estudia:** pipeline ABCD manual y clasificadores sobre un subconjunto de HAM10000, junto con modelos de imagen.
- **Leer:** definición de características manuales y comparación de enfoques. El registro consultado el 16-12-2026 sigue siendo arXiv:2601.15539; no se localizó en ese registro una publicación de revista/conferencia. Tratarlo como preprint y volver a comprobar el estado al citarlo en la memoria final.
- **Decisión:** motivar una comparación exploratoria entre características inspiradas en ABCD y aprendizaje desde píxeles.
- **Límite:** preprint no revisado por pares; subconjunto/protocolo no equivalen a nuestros splits por lesión.
- **Preprint:** [arXiv:2601.15539](https://arxiv.org/abs/2601.15539).

### Usama, Naeem y Mirza (2022), *Multi-Class Skin Lesions Classification Using Deep Features* (`usama2022deepfeatures`)

- **Estudia:** transfer learning con Darknet53/InceptionV3, extracción profunda, selección de features y clasificadores.
- **Leer:** arquitectura de extracción y etapa donde comparan clasificadores.
- **Decisión:** documentar deep feature extraction como representación separada.
- **Límite:** usa augmentación/selección y protocolo propio; sus resultados no se comparan directamente con este baseline congelado.
- **Artículo:** [Sensors, DOI](https://doi.org/10.3390/s22218311) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9658979/).

### Almaraz-Damian et al. (2020), fusión manual y profunda (`almaraz2020fusion`)

- **Estudia:** fusión de características ABCD handcrafted y deep features usando medidas de información mutua para melanoma/nevus.
- **Leer:** cómo definen fusión y selección de variables.
- **Decisión:** respalda feature fusion como una familia metodológica existente.
- **Límite:** tarea binaria y pipeline específico; no es la misma fusión simple por concatenación de este proyecto.
- **Artículo:** [Entropy, DOI](https://doi.org/10.3390/e22040484) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7516968/).

## Federated learning y privacidad

### McMahan et al. (2017), FedAvg (`mcmahan2017communication`)

- **Estudia:** entrenamiento de redes distribuidas con promediado iterativo local.
- **Leer:** algoritmo, hipótesis de datos descentralizados y evaluación de comunicación.
- **Decisión:** contextualiza rondas locales y agregación ponderada reutilizadas aquí.
- **Límite:** la simulación con scikit-learn y el clasificador fijo no reproduce el sistema profundo del artículo ni resuelve privacidad.
- **Artículo/PDF:** [PMLR](https://proceedings.mlr.press/v54/mcmahan17a.html).

### Ma et al. (2025), aprendizaje asíncrono y focal en lesiones (`ma2025asynchronous`)

- **Estudia:** aprendizaje federado asíncrono y tratamiento focal de escasez/desbalance en clasificación de lesiones.
- **Leer:** motivación de escasez local, métricas y estrategia de agregación.
- **Decisión:** orienta futuras extensiones a heterogeneidad y pocos datos locales.
- **Límite:** método y resultados publicados no se transfieren automáticamente al clasificador lineal ni a las particiones de este TFG.
- **Artículo:** [DOI](https://doi.org/10.1016/j.cmpb.2025.109073) · [registro institucional](https://hub.hku.hk/handle/10722/378758).

### Bonawitz et al. (2017), secure aggregation (`bonawitz2017secure`)

- **Estudia:** protocolo para que el servidor calcule una suma de vectores sin ver las contribuciones individuales bajo supuestos de protocolo.
- **Leer:** modelo de amenaza, tolerancia a desconexiones y requisitos criptográficos.
- **Decisión:** define una posible fase de protección de agregación, separada de FL básico.
- **Límite:** no protege por sí solo contra todas las filtraciones del modelo ni reemplaza el análisis de privacidad diferencial.
- **Artículo:** [ACM, DOI](https://doi.org/10.1145/3133956.3133982).

### Zhu, Liu y Han (2019), Deep Leakage from Gradients (`zhu2019deep`)

- **Estudia:** reconstrucción de datos de entrenamiento desde gradientes compartidos en determinadas condiciones.
- **Leer:** ataque, supuestos y ejemplos de reconstrucción.
- **Decisión:** justifica no presentar las actualizaciones como anónimas por defecto.
- **Límite:** no demuestra que cada intercambio de parámetros de este TFG permita la misma reconstrucción; sí demuestra que hace falta análisis de amenazas.
- **Artículo/PDF:** [NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/60a6c4002cc7b29142def8871531281a-Abstract.html).

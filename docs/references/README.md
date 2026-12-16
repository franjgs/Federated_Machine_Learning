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

## Itinerario de lectura priorizado para Paula

Lee primero los documentos que definen los datos y la evaluación, después los métodos de representación/clasificación y, al final, federación y privacidad. En cada artículo distingue los parámetros que el propio trabajo declara de los defaults del software. “No informado en las secciones consultadas” significa que no se debe completar por inferencia: consulta el texto completo/su suplemento antes de reproducirlo.

### 1. Dataset y validez de la evaluación

#### Tschandl et al. (2018), HAM10000

- **Secciones:** *Background & Summary*, *Methods*, *Data Records*, *Technical Validation* y *Usage Notes*; revisar especialmente la definición de etiquetas y la información de `lesion_id`.
- **Clasificadores/características:** es un descriptor de datos, no una comparación de clasificadores ni un extractor diseñado para el TFG. Incluye un InceptionV3 de cribado para distinguir dermatoscopia de close-ups/overviews.
- **Parámetros que sí da:** ese filtro de imágenes se entrenó 20 épocas con SGD, tasa inicial `0.0003`, decay gamma `0.1` en épocas 7 y 13, batch 64. Son parámetros del filtro de calidad, no del clasificador final de lesiones.
- **Límites:** 10.015 imágenes de dos fuentes clínicas, protocolos/dispositivos y períodos diferentes; ground truth de procedencia variable, aunque 53,3 % tiene confirmación patológica. Algunas lesiones aparecen en varias imágenes. No representa todos los hospitales/poblaciones. `akiec` agrupa queratosis actínica y carcinoma intraepitelial; el propio descriptor señala que son variantes no invasivas con interpretaciones clínicas diversas.
- **Referencia:** [Scientific Data / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/).

#### Kassem et al. (2021), revisión sistemática

- **Secciones:** métodos de búsqueda/selección y síntesis de resultados; tablas de estudios y discusión de retos (datasets pequeños, selección ad hoc de imágenes y sesgos). Consulta el artículo completo para localizar qué protocolo corresponde a cada estudio primario.
- **Clasificadores/características:** sintetiza ML tradicional y deep learning; no define un clasificador ni una representación propios. Los resultados agregados no son directamente comparables entre datasets y particiones diferentes.
- **Parámetros:** una revisión de trabajos heterogéneos; no existe un conjunto único de hiperparámetros del artículo que se pueda trasladar al baseline.
- **Límites:** 53 artículos ML y 49 deep learning en su corpus; la calidad/compatibilidad de evaluaciones es heterogénea y la revisión cubre publicaciones hasta su fecha.
- **Referencia:** [Diagnostics, artículo completo](https://www.mdpi.com/2075-4418/11/8/1390).

### 2. Mapa de familias de métodos

#### Adegun y Viriri (2021), survey de deep learning

- **Secciones para buscar:** taxonomía, preprocesamiento/segmentación, clasificación y discusión de desafíos; compara enfoques publicados, no un pipeline experimental único.
- **Clasificadores/características:** familias de CNN y aprendizaje profundo sobre imágenes; usarlo para distinguir extracción de representación, clasificación y segmentación. No propone un único vector manual reproducible.
- **Parámetros:** no hay hiperparámetros únicos del survey. Los valores pertenecen a los artículos revisados y hay que regresar a su fuente primaria.
- **Límites:** revisión hasta 2020/2021; no evalúa los splits agrupados de este repositorio ni valida un modelo para uso clínico.
- **Referencia:** [Artificial Intelligence Review](https://doi.org/10.1007/s10462-020-09865-y).

#### Hasan et al. (2023), survey de segmentación/clasificación

- **Secciones para buscar:** criterios de búsqueda, datasets, preprocesamiento, segmentación, extracción de características, clasificación, evaluación y tendencias.
- **Clasificadores/características:** resume 594 publicaciones (356 de segmentación y 238 de clasificación) de 2011–2022, con familias manuales, ML y deep learning. No hay un clasificador/feature vector único del survey.
- **Parámetros:** los del corpus de estudios; no existe una configuración común respaldada por esta revisión. Anota valores solo de cada estudio primario.
- **Límites:** describe frecuencia de uso/tendencias, que no demuestran cuál método es mejor para HAM10000 ni para esta partición.
- **Referencia:** [PubMed / ficha del artículo](https://pubmed.ncbi.nlm.nih.gov/36774890/).

### 3. Representaciones y clasificadores sobre lesiones

#### Almaraz-Damian et al. (2020), fusión ABCD + deep

- **Secciones:** *Materials and Methods* (segmentación, *Handcraft Features*, extracción deep y fusión por información mutua) y *Results and Discussion* (configuración experimental, métricas y comparación de clasificadores).
- **Clasificadores:** regresión logística, SVM lineal, SVM RBF y Relevant Vector Machine.
- **Características:** descriptores manuales de forma, color y textura inspirados en ABCD más activaciones de CNN preentrenadas en ImageNet; selección/fusión por información mutua. La tabla de arquitecturas incluye VGG16/19, ResNet50, InceptionV3, MobileNet y otras.
- **Parámetros:** el texto describe umbral de selección basado en la media de MI y reporta entorno/librerías; las secciones consultadas no especifican una rejilla completa comparable de `C`/`gamma` para SVM. No copiar valores no declarados.
- **Límites:** tarea binaria melanoma/benigno y pipeline/segmentación propios en ISIC 2018; la fusión por MI no es la concatenación de features de este repositorio. Sus resultados no equivalen a los splits HAM10000 agrupados por lesión usados aquí.
- **Referencia:** [Entropy, artículo completo](https://www.mdpi.com/1099-4300/22/4/484).

#### Usama et al. (2022), deep features multiclase

- **Secciones:** §3 *Proposed Architecture* (dataset, augmentación, transfer learning, MFO y clasificación); §4 *Experiments and Results*; §5 discusión.
- **Clasificadores:** SVM lineal, cúbica y cuadrática; discriminante lineal; KNN fine/medium/coarse; ensemble subspace discriminant y ensemble subspace KNN.
- **Características:** activaciones profundas de Darknet53 e InceptionV3; combinación de vectores y selección/reducción con Moth-Flame Optimization. Se aplican ajustes de contraste, brillo y nitidez para balancear clases.
- **Parámetros disponibles:** §4.1 informa validación 10-fold, división 50/50 descrita para train/test, tasa de aprendizaje `0.001` y minibatch 8 para el entrenamiento de las CNN. No son `C`/`gamma` de los SVM. La selección de los modos KNN también se describe como variantes categóricas; no infieras rangos no reportados.
- **Límites:** HAM10000 muy desbalanceado antes de augmentación; el protocolo difiere del split por `lesion_id` de esta plataforma y las secciones consultadas no describen separación por lesión. No compares directamente sus exactitudes. Revisa con cuidado tablas y texto porque hay valores inconsistentes/errores tipográficos en el informe de resultados del artículo.
- **Referencia:** [Sensors, artículo completo](https://www.mdpi.com/1424-8220/22/21/8311).

#### Khreis et al. (2026), preprint ABCD

- **Secciones:** resumen y método/resultados del PDF de seis páginas; la ficha de arXiv identifica versión v1 del 21-01-2026. Volver a comprobar estado editorial al redactar la memoria.
- **Clasificadores:** regresión logística, Random Forest y SVM en el contraste tradicional; EfficientNet-B0 transferido; CNN propia de tres capas entrenada desde cero.
- **Características:** cinco variables ABCD/TDS diseñadas a mano sobre 1.000 imágenes de HAM10000; también compara entrada de imagen. El resumen informa cuello de botella con cinco números y cambio de dominio de EfficientNet-B0.
- **Parámetros:** la ficha/abstract consultados no dan `C`, `gamma`, parámetros de Random Forest, tasa/épocas de CNN ni split detallado. No completar esos valores por intuición; revisar el PDF si fueran importantes.
- **Límites:** preprint no revisado por pares, subconjunto y protocolo propios, y no equivalente a cohortes/splits por lesión del proyecto.
- **Referencia:** [arXiv:2601.15539](https://arxiv.org/abs/2601.15539).

### 4. Aprendizaje federado

#### McMahan et al. (2017), FedAvg

- **Secciones:** algoritmo FedAvg y configuración experimental; distinguir las ecuaciones/variables del algoritmo de los valores usados en cada tarea del artículo.
- **Clasificador/características:** redes neuronales deep entrenadas localmente; las entradas son los datos de las tareas del paper, no un vector ABCD/GLCM.
- **Parámetros:** el algoritmo define variables como clientes participantes (`C`), épocas locales (`E`) y tamaño de minibatch (`B`); los valores concretos cambian entre experimentos. No son defaults transferibles a sklearn SGD ni a este TFG.
- **Límites:** evaluación de redes y datasets propios; no implica privacidad diferencial, secure aggregation ni equivalencia con la simulación lineal de este repositorio.
- **Referencia:** [PMLR, texto y PDF](https://proceedings.mlr.press/v54/mcmahan17a.html).

#### Ma et al. (2025), async/focal FL en lesiones

- **Secciones:** motivación de escasez/no-IID, método de actualizaciones asíncronas focales, experimentos/sensibilidad y limitaciones.
- **Clasificador/características:** clasificador de imágenes de tres clases en escenario de teledermatología; los 1.268 registros distribuidos entre 798 dispositivos modelan nodos con escasez y desbalance. No es una comparación de handcrafted/deep vectors intercambiables.
- **Parámetros disponibles en resumen/editorial:** comunica métricas de FedAvg, FedProx, FedNova y método propuesto, y 40 épocas globales para los resultados destacados. El resumen consultado no ofrece la arquitectura completa ni una tabla reproducible de hiperparámetros; consultarla en el artículo/suplemento.
- **Límites:** diseño, clases y datos específicos; resultados no se transfieren automáticamente al clasificador lineal ni al muestreo de este TFG.
- **Referencia:** [Computer Methods and Programs in Biomedicine](https://doi.org/10.1016/j.cmpb.2025.109073).

### 5. Seguridad y privacidad

#### Zhu et al. (2019), Deep Leakage from Gradients

- **Secciones:** algoritmo de reconstrucción, experimentos y supuestos/defensas.
- **Modelo/características:** demuestra reconstrucción de ejemplos a partir de gradientes compartidos en modelos de visión y lenguaje; no propone features dermatoscópicas.
- **Parámetros:** los valores pertenecen a los ataques/modelos experimentales; no hay una receta universal para evaluar fuga de un `SGDClassifier` agregado. Anota arquitectura, lote y conocimiento del atacante al reproducir el ataque.
- **Límites:** demuestra posibilidad bajo condiciones experimentales específicas; no prueba que cada actualización de esta plataforma permita reconstrucción idéntica.
- **Referencia:** [NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/hash/60a6c4002cc7b29142def8871531281a-Abstract.html).

#### Bonawitz et al. (2017), secure aggregation

- **Secciones:** protocolo, modelo de amenaza, abandono de clientes y análisis de comunicación/seguridad.
- **Modelo/características:** agregación segura de vectores de actualización para aprendizaje distribuido; no clasificador ni extractor dermatológico.
- **Parámetros:** especifica requisitos criptográficos y umbrales del protocolo, no hiperparámetros de clasificación. En un diseño futuro Paula tendría que fijar umbral de participantes, tolerancia a dropouts, adversario y colusión.
- **Límites:** protege la visibilidad de contribuciones individuales bajo los supuestos del protocolo; no ofrece por sí sola privacidad diferencial ni protege automáticamente el modelo global que se entrega a los clientes.
- **Referencia:** [ACM, DOI](https://doi.org/10.1145/3133956.3133982).

Al cerrar cada lectura, Paula puede añadir notas a la memoria con (a) sección/página consultada, (b) valor literal y unidad, (c) si es valor del paper o default del software, y (d) qué diferencia de datos/protocolo impide una comparación directa.

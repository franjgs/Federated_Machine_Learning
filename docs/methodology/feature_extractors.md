# Extractores de características

La interfaz común convierte una imagen del nodo edge en un vector de ancho fijo. El clasificador posterior consume el vector; no recibe el extractor como parte de su entrenamiento.

| Configuración | Implementación | Dimensión | Estado |
|---|---|---:|---|
| `handcrafted` | `VisionPipeline` existente: segmentación y ABCD + GLCM | 11 | Baseline existente, envuelto sin cambiar su extracción |
| `deep` | ResNet18 ImageNet, capa final reemplazada por identidad, parámetros congelados y `eval()` | Leída de `fc.in_features` (512 en ResNet18 estándar) | Nueva extracción; usar el valor que reporte la versión/pesos efectivamente cargados |
| `fusion` | Concatenación handcrafted seguida del embedding deep | 11 + dimensión deep | Dimensión y orden calculados desde ambos extractores; ambos componentes deben ser válidos, finitos, de ancho esperado y no nulos |

La caché de cada extractor es independiente. Una caché deep o fusion con más filas que handcrafted no demuestra que sus IDs handcrafted sean válidos. Las comparaciones deben usar la intersección exacta de `image_id` válidos y una única tabla de particiones agrupada por `lesion_id`, reutilizada por los tres extractores. Cambios del contrato de validez requieren una versión de extractor nueva para que no se carguen cachés antiguas como actuales.

ResNet18 es una CNN residual de tamaño moderado: es un primer extractor reproducible y más pequeño que redes de clasificación de mayor escala. No se presupone que cualquier futura arquitectura tenga 512 dimensiones. El preprocesamiento se obtiene del objeto de pesos de Torchvision usado por el modelo e incluye redimensionado, recorte y normalización esperados por esos pesos.

El extractor elige CUDA si está disponible, después MPS y finalmente CPU. La selección de MPS depende de `torch.backends.mps.is_available()` en el proceso que ejecuta el experimento; que PyTorch se haya compilado con soporte MPS por sí solo no garantiza que la inferencia use MPS. La validación pequeña de Macario está registrada en resultados y se ejecutó en CPU porque MPS no estaba disponible en el entorno Conda activo.

## Cachés y errores

Cada representación usa una ruta de caché distinta. El manifiesto registra el tipo/versión, arquitectura y pesos, configuración de preprocesamiento, dimensión, orden de columnas y huella básica de metadata. La caché conserva `image_id`, `lesion_id` y `dx`. En cachés antiguas se recupera `lesion_id` desde HAM10000 metadata original; no se permite ejecutar la partición principal si falta.

El builder separa filas válidas de fallos por imagen, con el motivo. Una caché legacy no guardó el motivo de sus exclusiones; se informa como no atribuible, sin inventar el error concreto. La comparación entre extractores usa únicamente la intersección de IDs válidos y guarda los conteos de fallos por extractor.

Las imágenes y vectores deben permanecer en el edge en el escenario objetivo. La simulación local actual precalcula representaciones para experimentar, pero eso no debe confundirse con un despliegue clínico ni con transferencia real de los datos.

# Hoja de ruta

## Fase actual

- Evolución incremental del código de la rama `refactor/federated-model-architecture`.
- Extractores handcrafted, deep y fusion con una interfaz común y cachés trazables.
- Comparación logística binaria principal de handcrafted, deep y fusion, sobre las mismas imágenes y particiones agrupadas por `lesion_id`.
- Primera corrida binaria de HAM10000 completa registrada; pendiente cerrar la trazabilidad de la caché handcrafted legacy.
- Separación entre modelo inicial, federado, centralizado con muestras federadas y centralizado con todo el entrenamiento.
- Pruebas sintéticas para fusión, dimensiones, fallos, separación por lesión y estado SGD.

## Siguientes etapas

1. Revalidar la procedencia del cache handcrafted legacy y guardar una corrida asociada a un estado versionado antes de fijar resultados definitivos.
2. Mantener el experimento de siete clases como extensión multiclase con el mismo protocolo de partición.
3. Añadir SVM RBF centralizada y MLP con el mismo protocolo y representación.
4. Contrastar la línea CNN end-to-end como experimento aparte.
5. Definir cohortes/clientes clínicamente interpretables y simulación de etiquetas confirmadas tardíamente.
6. Separar servidor y edge y diseñar mensajes/comunicación.
7. Evaluar secure aggregation y privacidad diferencial con garantías cuantificadas.

Cada fase distinguirá código implementado, pruebas sintéticas y experimentos pendientes. No se publican ni fusionan cambios sin revisión conjunta.

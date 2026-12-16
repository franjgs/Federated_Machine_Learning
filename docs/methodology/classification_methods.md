# Metodologías de clasificación de lesiones

La tarea de clasificación recibe una imagen y asigna una clase. Las metodologías difieren en cómo construyen la representación antes de predecir.

## Cuatro familias

| Familia | Representación | Clasificación | Ventaja para este estudio | Límite principal |
|---|---|---|---|---|
| Handcrafted features | Medidas diseñadas a mano (forma, color, textura) | ML convencional | Ligera e inspeccionable; baseline histórico del repositorio | Resume una imagen compleja en pocas medidas y depende de segmentación/preprocesado |
| End-to-end deep learning | La propia red aprende los patrones desde píxeles | Cabeza neuronal integrada | Aprende conjuntamente representación y predicción | Requiere más datos/cómputo y sus actualizaciones federadas pueden ser grandes |
| Deep feature extraction | Activaciones de una CNN preentrenada congelada | Clasificador separado | Permite cambiar clasificador sin volver a entrenar la CNN | Existe cambio de dominio desde ImageNet; la representación queda fija |
| Feature fusion | Concatenación de variables manuales y neuronales | Clasificador separado | Combina información diseñada e información visual aprendida | Aumenta dimensión y puede duplicar información o necesitar normalización |

No son cuatro clasificadores intercambiables: las dos decisiones son la representación y el clasificador. El modo centralizado/federado es una tercera decisión independiente.

## Tarea experimental principal

La primera comparación del proyecto es binaria y utiliza regresión logística en los extractores handcrafted, deep y fusion. La configuración `configs/ham10000_binary_label_map.json` asigna clase 0 a `nv`, `bkl`, `vasc` y `df`, y clase 1 a `mel`, `bcc` y `akiec`. Esta es una definición operacional sobre las etiquetas HAM10000; `akiec` agrupa queratosis actínica y carcinoma intraepitelial y no debe tratarse como una clase clínica homogénea. El mapeo es una decisión experimental configurable, no una indicación diagnóstica [protocolo](experimental_protocol.md).

Las siete etiquetas originales permanecen en la metadata, particiones y cachés. El runner transforma `y` en memoria solo durante entrenamiento/evaluación. La opción `--task multiclass` permite la extensión posterior con las siete clases, sin cambiar ni invalidar características.

## Línea end-to-end existente

El repositorio conserva `models/image_models/cnn_model.py` y el experimento federado sobre imagen. Esa línea sigue siendo útil como comparación futura, pero no se mezcla con la primera comparativa feature-based: su arquitectura actual actualiza la CNN completa y responde a una pregunta distinta.

## Interpretación del baseline manual

La extracción existente genera 11 dimensiones: `AsymIdx`, `Eccentricity`, `CI`, `StdR`, `StdG`, `StdB`, `Diameter`, y cuatro propiedades GLCM (`Correlation`, `Homogeneity`, `Energy`, `Contrast`). Está inspirada en ABCD, pero no implementa por completo todas las estructuras dermatoscópicas de la regla ABCD. Sus valores y orden se mantienen como baseline reproducible.

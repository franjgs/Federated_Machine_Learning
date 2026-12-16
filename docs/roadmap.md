# Hoja de ruta del TFG

## Objetivo fundamental

Entregar a Paula una plataforma local, funcional, reproducible y bien documentada para investigar clasificación de lesiones y una simulación federada. El TFG comprende comprender, evaluar y extender de forma acotada esta base con supervisión académica. La plataforma no es un sistema clínico desplegado ni una red federada segura.

## Objetivos fundamentales de la plataforma

1. Preparar el entorno Conda, cargar HAM10000 local y reproducir verificaciones ligeras desde el [README](../README.md).
2. Entender el contrato de los extractores handcrafted, deep y fusion, el contenido/versión de cachés y el registro de fallos.
3. Garantizar particiones reproducibles agrupadas por `lesion_id`; el tamaño seed es aproximado por el tamaño de grupos enteros.
4. Comprender SGD logístico incremental, MLP disponible, escenarios de entrenamiento, agregación, normalización, métricas y selección solo con validación.
5. Poder repetir una corrida con configuración/commit versionados, conocer qué artefactos generará y reportar límites y resultados negativos.
6. Describir explícitamente el alcance simulado y los requisitos de privacidad sin presentar mecanismos no implementados como garantías.

## Estado y deuda conocida

- Esta rama corrige la selección seed/pool que invertía los índices de `StratifiedGroupKFold.split()` y añade pruebas de regresión para seed menor/mayor al 50 %, tamaño aproximado, cobertura, clases, disjunción y reproducibilidad.
- Los informes binarios previos se conservan como **históricos**. Usaron 6.423 imágenes en seed y 530 en pool al solicitar `seed_size=500`, debido al error de asignación. Además, la caché handcrafted histórica carecía de manifiesto y registro individual de las 87 exclusiones. No deben interpretarse como resultados de la partición prevista ni como resultado definitivo.
- El smoke test balanceado de 350 imágenes permanece preliminar e histórico; no representa la distribución HAM10000 y también precede a esta corrección de particiones.
- No se recalculan características ni se repiten experimentos completos en esta revisión.

## Trabajo de TFG posible después de la entrega

Paula puede acordar con su dirección una pregunta y alcance acotados, por ejemplo:

- Investigar la procedencia de la caché legacy y decidir si los datos/recursos permiten una extracción y réplica trazables.
- Estudiar sensibilidad de hiperparámetros del clasificador con validación y particiones agrupadas, sin consultar test para seleccionar.
- Comparar las siete clases originales o una tarea binaria clínicamente justificada.
- Analizar heterogeneidad de clientes, escasez local o etiquetas confirmadas con retraso.
- Comparar CNN end-to-end con el pipeline basado en vectores como experimento independiente.
- Especificar un modelo de amenaza y diseñar una evaluación de privacidad antes de proponer mecanismos.

## Extensiones opcionales; no son requisitos de la plataforma

- SVM RBF centralizada, optimización del MLP o nuevos extractores.
- Entrenamiento asíncrono, despliegue en procesos/nodos separados y transporte real.
- Secure aggregation, privacidad diferencial o protección de parámetros frente a clientes edge.
- Integración clínica, interfaz para profesionales, validación externa o uso asistencial.

Una extensión no se considera terminada solo por añadir código: debe tener protocolo, comparación adecuada, trazabilidad y límites documentados. No ampliar la plataforma de base con componentes de despliegue clínico o seguridad sin una pregunta y diseño aprobados para el TFG.

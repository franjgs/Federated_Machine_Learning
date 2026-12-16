# Arquitectura federada y problemas de privacidad

## Qué ejecuta hoy la plataforma

La implementación actual es una **simulación en un proceso**. Reutiliza un simulador de clientes y agregación ponderada de parámetros de un `SGDClassifier`; no existe transporte cliente-servidor real, despliegue edge, identidad de nodos, protocolo criptográfico, secure aggregation ni privacidad diferencial formal. El extractor de características queda fijo. El simulador recibe vectores y etiquetas de las particiones en memoria.

Un protocolo antiguo en `edge/mobile_app.py` construía paquetes con `features` y etiqueta, y el placeholder `server/hospital_server.py` los aceptaba. El método legacy está deshabilitado y el servidor rechaza esos campos. Esos módulos contienen imports legacy y no son una implementación desplegable.

## Tres activos y tres relaciones de confianza

La expresión “los datos no salen del edge” solo describe parte del objetivo. Deben analizarse por separado los activos, quién los origina y quién podría observarlos.

| Activo | Origen y lugar previsto | Riesgo que se debe analizar |
|---|---|---|
| Imágenes, features y etiquetas clínicas confirmadas de usuarios | Se generan/obtienen en cada nodo clínico y deben permanecer allí en el escenario conceptual. | El envío accidental, registros, copias, telemetría o backups pueden revelar datos. Un embedding/feature vector puede conservar información identificable o sensible; confirmar la etiqueta también revela información de salud. La etiqueta puede vincularse a una persona aunque no se envíe la imagen. |
| Datos de entrenamiento del hospital (seed y datos locales del hospital) | Permanecen bajo control del hospital y se usan para entrenar/distribuir el modelo global. | El protocolo debe protegerlos frente a clientes edge, otros hospitales y operadores/servidores no autorizados. No basta con que los datos de edge sigan locales: el modelo o las respuestas del hospital pueden revelar información sobre el seed. |
| Parámetros, arquitectura y estado del modelo hospitalario | Se originan en el hospital y se distribuyen a nodos edge para predicción y actualización local. | Un cliente puede inspeccionar pesos, hacer extracción del modelo, inferencia de pertenencia o análisis de capacidades y datos de entrenamiento. Hay que decidir si los parámetros son confidenciales, qué parte se distribuye y qué acceso/modelo de uso se permite. |

Estos límites deben incluir también metadatos de comunicación (identidad, tiempos, frecuencia, tamaño de actualización) y el estado del optimizador/escalador si se distribuye. No se debe tratar una actualización de parámetros como anónima por defecto. Los ataques de reconstrucción desde gradientes se han demostrado bajo supuestos concretos [Zhu et al.](../references/README.md#zhu-liu-y-han-2019-deep-leakage-from-gradients).

## Requisitos para diseñar una solución después

Antes de implementar transporte o mecanismos de protección, el TFG debe definir:

1. **Datos y sujetos:** usuario/lesión como unidad de privacidad; tratamiento de imagen, feature, etiqueta confirmada, logs y metadatos; retención, borrado y control de acceso.
2. **Participantes y adversarios:** hospital honesto o curioso, edge curioso o malicioso, cliente comprometido, operador del servidor, colusión y observador de red; qué entidades se confían mutuamente.
3. **Dirección del flujo:** qué modelo/estado descarga el edge; qué actualizaciones devuelve; si viajan gradientes, diferencias de pesos o parámetros completos; frecuencia, versionado y rechazo de mensajes inválidos.
4. **Protección del seed hospitalario:** análisis de filtración a través de parámetros globales, salidas de inferencia y actualizaciones sucesivas; definir qué se protege del hospital y frente a qué participante.
5. **Protección de las contribuciones edge:** secure aggregation requiere supuestos, umbral mínimo de participantes, tratamiento de desconexiones y colusión; no oculta por sí misma el modelo global distribuido al edge.
6. **Garantías cuantificables:** si se propone privacidad diferencial, especificar unidad (registro, lesión o cliente), clipping, mecanismo, composición entre rondas, presupuesto y utilidad. Añadir ruido gaussiano sin esas cantidades no constituye una garantía.
7. **Operación y evaluación:** autenticación, cifrado en tránsito/en reposo, gestión y rotación de claves, auditoría, actualizaciones de modelo, fallos y pruebas de fuga frente al modelo de amenaza elegido.

Secure aggregation puede ocultar contribuciones individuales al servidor dentro de los supuestos del protocolo; no protege por sí solo contra inferencia desde el modelo agregado, la exposición del modelo del hospital a clientes ni todo adversario. La simulación actual no proporciona estas propiedades ni permite medirlas.

## Problemas abiertos; soluciones fuera del alcance actual

- No está definido el modelo de amenaza, los responsables de datos ni el límite entre hospital, edge y operador.
- Las imágenes/labels permanecen localmente solo en la simulación; el código no crea nodos aislados ni transporte.
- Las características no son automáticamente anónimas; falta evaluar su contenido y riesgo de vinculación.
- Los parámetros globales y el estado de SGD pueden filtrar información del seed y son visibles a los clientes simulados.
- No hay secure aggregation ni presupuesto diferencial; `privacy_noise_std` experimental no es una garantía.
- El cliente/servidor legacy necesita una revisión separada antes de reutilizarlo.

Esta fase documenta requisitos y riesgos; no implementa sus mitigaciones.

# Arquitectura federada y límites de privacidad

El escenario previsto tiene un hospital que entrena/distribuye el modelo global y nodos edge que mantienen localmente imágenes, características y etiquetas confirmadas. Tras la revisión clínica, el edge actualiza el clasificador y envía una actualización protegida para agregación. El extractor de características queda congelado; en esta primera línea feature-based solo se actualizan parámetros del clasificador.

La implementación actual es una **simulación en un proceso**. Reutiliza el simulador de clientes y la agregación lineal ponderada ya existentes. No hay transporte cliente-servidor real, identidad/gestión de nodos, protocolo seguro, secure aggregation ni privacidad diferencial formal.

Se identificó un protocolo antiguo en `edge/mobile_app.py` que construía un paquete con `features` y etiqueta, y un servidor placeholder en `server/hospital_server.py` que los aceptaba. El método legacy ahora falla explícitamente y el servidor rechaza esos campos. Esos módulos tampoco son la implementación federada principal y contienen imports de rutas/modelos legacy; no deben considerarse un cliente/servidor desplegable.

Las actualizaciones del modelo pueden filtrar información; el hecho de no enviar la imagen no constituye una garantía por sí mismo. Añadir ruido gaussiano sin clipping, presupuesto, calibración y análisis de privacidad no permite afirmar una garantía formal de privacidad diferencial. Secure aggregation reduce la visibilidad de contribuciones individuales bajo supuestos concretos, pero también requiere especificar adversario, umbrales y fallos.

El módulo edge y los flujos antiguos deben revisarse antes de reutilizarlos como despliegue: cualquier código que envíe directamente vectores de características o etiquetas al hospital no satisface el escenario objetivo. La simulación experimental no demuestra que esos datos viajen de forma privada.

## Extensiones futuras

- Confirmación clínica diferida, con el intervalo entre predicción y etiqueta auditado.
- Escenarios con muy pocas muestras etiquetadas por paciente y sesgo de selección de qué imágenes se etiquetan.
- Procesos separados para hospital y clientes edge, comunicación real y operación asíncrona.
- Secure aggregation y privacidad diferencial calibrada, con análisis de fuga y presupuesto.

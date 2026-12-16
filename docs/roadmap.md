# Hoja de ruta

## Estado actual de la plataforma

- La rama `feature/modular-feature-extraction` contiene extractores handcrafted, deep y fusion, contratos comunes y cachés separadas.
- La comparación logística binaria ya está ejecutada sobre IDs comunes y particiones agrupadas por `lesion_id`; no repetirla ni recalcular características como parte de esta revisión documental.
- Los resultados siguen siendo provisionales por la caché handcrafted legacy sin manifiesto y sin motivos individuales para sus exclusiones. La corrida también se hizo con cambios locales sin commit.
- La documentación explica la simulación local, los cuatro escenarios, el estado del optimizador y los límites de privacidad. No es un despliegue edge/hospital ni una validación clínica.

## Revisión documental completada en esta fase

- Bibliografía anotada vinculada por claves BibTeX; el estado del preprint de Khreis queda fechado y debe volver a comprobarse cuando se redacte la memoria final.
- Protocolo y resultados aclaran el significado operacional del mapeo binario, la heterogeneidad de `akiec`, los límites de HAM10000 y la falta de incertidumbre estadística en la corrida registrada.
- El informe conserva su estado provisional por la caché handcrafted legacy y la ausencia de commit limpio al ejecutar. No se repitieron experimentos ni extracciones.
- La arquitectura y la privacidad se describen como simulación local, sin transporte ni garantías formales de privacidad.

## Próximos pasos de plataforma para Paula

1. Usar [README](../README.md) y [environment.yml](../environment.yml) para preparar el entorno y localizar el dataset; ejecutar primero verificaciones ligeras. La comparación completa es una ejecución experimental costosa, no un paso de instalación.
2. Elegir con dirección del TFG una extensión acotada de la sección siguiente. Mantener el protocolo, las particiones y el registro de artefactos documentados.
3. Si se quiere convertir la comparación actual en resultado definitivo, acordar primero si se puede investigar la procedencia de la caché legacy y planificar una réplica versionada. Esta revisión no la recalcula.

## Extensiones opcionales del TFG

- Revalidar la procedencia de la caché handcrafted y, si los datos/recursos lo permiten, planificar una réplica trazable asociada a un commit.
- Comparar las siete clases originales con el mismo protocolo agrupado por lesión.
- Añadir SVM RBF centralizada o MLP sobre las mismas representaciones.
- Contrastar CNN end-to-end como pregunta experimental independiente.
- Diseñar cohortes edge realistas y estudiar etiquetas confirmadas con retraso.
- Separar procesos hospital/edge y definir comunicación; después estudiar secure aggregation y privacidad diferencial con modelo de amenaza y garantías cuantificadas.

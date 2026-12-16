# Protocolo experimental

## Particiones y comparabilidad

1. Construir un índice de imágenes válidas y `lesion_id` desde metadata HAM10000.
2. Ejecutar cada extractor y guardar, por separado, las imágenes procesadas y los fallos con causa disponible.
3. Para la tabla comparativa de extractores, tomar la intersección de `image_id` procesados por todos los extractores elegidos.
4. Crear una sola asignación agrupada por `lesion_id` y reutilizarla sin cambios para cada extractor.
5. Dividir en entrenamiento, validación y test. Dentro de entrenamiento, separar seed hospitalario y pool de clientes edge, también por grupos.

Ninguna lesión puede cruzar particiones. La misma tabla de IDs y la semilla se guarda junto a resultados. Agrupar por lesión evita que imágenes de una misma lesión aparezcan a ambos lados de la evaluación, una consideración necesaria porque HAM10000 contiene lesiones con varias imágenes y procede de dos centros/fuentes [tschandl2018ham10000]. Esta medida no convierte el conjunto en una muestra representativa de hospitales, dispositivos o población general.

El escenario principal es binario. No se encontró un criterio binario previo documentado en el historial consultable del repositorio; por ello se usa la propuesta configurable de `configs/ham10000_binary_label_map.json`: clase 0 = `nv`, `bkl`, `vasc`, `df`; clase 1 = `mel`, `bcc`, `akiec`. La clase 1 es una **definición operacional de la tarea** basada en las etiquetas HAM10000. `akiec` agrupa queratosis actínica y carcinoma intraepitelial; por tanto, no debe describirse como una clase clínica homogénea ni interpretarse como diagnóstico individual. El mapeo requiere justificación y supervisión clínica antes de atribuirle significado clínico. Esta agrupación define una tarea experimental, no una afirmación diagnóstica [tschandl2018ham10000].

La metadata conserva siempre las siete etiquetas `dx`. El mapeo se aplica en memoria al construir `y` para ajuste y evaluación, no se escribe sobre metadata, particiones ni cachés de características. El runner acepta otro JSON mediante `--binary-label-map`. La extensión multiclase se ejecuta con `--task multiclass`, sin transformar etiquetas.

## Cuatro escenarios

| Escenario | Muestras usadas para ajustar | Uso de validación/test |
|---|---|---|
| Modelo inicial | Solo seed hospitalario | Validación para seguimiento de rondas; test final |
| Federado | Seed más actualizaciones locales sobre pool | Rondas fijadas; test solo al final |
| Centralizado comparable | Seed más las mismas imágenes únicas que recibieron los clientes | Test final con la misma partición |
| Centralizado completo | Seed y todo el pool de entrenamiento disponible | Referencia superior de disponibilidad; test final |

La tabla de resultados debe indicar las imágenes realmente usadas, ya que el muestreo local puede visitar una parte del pool o volver a verla en rondas distintas. Las métricas se calculan sobre un test común. En el escenario binario se reportan balanced accuracy, sensibilidad, especificidad, precision y F1 de la clase positiva (`1`), ROC-AUC y matriz de confusión. La etiqueta positiva queda registrada. En multiclase se mantienen las métricas multiclase, incluido macro F1, y una matriz 7×7.

La primera comparación registrada es una única partición y una única configuración; sus diferencias son descriptivas y no incluyen intervalos de confianza ni estimación de variabilidad entre semillas. No se deben presentar diferencias pequeñas como evidencia de superioridad estadística. La caché handcrafted usada es legacy y no permite atribuir las causas de sus exclusiones; hasta resolver esa limitación, los resultados correspondientes mantienen estado provisional [binary_logistic_comparison.md](../results/binary_logistic_comparison.md).

## Trazabilidad

Cada corrida debe guardar commit Git, dataset/versión, IDs de partición, extractor/dimensión/orden, clasificador/hiperparámetros, scaler, semilla, versiones de paquetes, configuración federada y métricas. Antes de iniciar una nueva extracción o experimento, comprobar si existe un artefacto compatible y documentado que pueda reutilizarse; registrar de forma explícita la razón si se necesita recalcular. Resultados sintéticos de tests no se presentan como resultados HAM10000. No se suben imágenes, modelos grandes, credenciales ni PDFs sin permiso de redistribución.

# Protocolo experimental

## Particiones y comparabilidad

1. Construir un índice de imágenes válidas y `lesion_id` desde metadata HAM10000.
2. Ejecutar cada extractor y guardar, por separado, las imágenes procesadas y los fallos con causa disponible.
3. Para la tabla comparativa de extractores, tomar la intersección de `image_id` procesados por todos los extractores elegidos.
4. Crear una sola asignación agrupada por `lesion_id` y reutilizarla sin cambios para cada extractor.
5. Dividir en entrenamiento, validación y test. Dentro de entrenamiento, separar seed hospitalario y pool de clientes edge, también por grupos.

Ninguna lesión puede cruzar particiones. La misma tabla de IDs y la semilla se guarda junto a resultados. El escenario principal es binario. No se encontró un criterio binario previo documentado en el historial consultable del repositorio; por ello se usa la propuesta configurable de `configs/ham10000_binary_label_map.json`: clase 0 = `nv`, `bkl`, `vasc`, `df`; clase 1 = `mel`, `bcc`, `akiec`. La clase 1 agrupa lesiones malignas o premalignas. Esta agrupación define una tarea experimental y no una afirmación diagnóstica.

La metadata conserva siempre las siete etiquetas `dx`. El mapeo se aplica en memoria al construir `y` para ajuste y evaluación, no se escribe sobre metadata, particiones ni cachés de características. El runner acepta otro JSON mediante `--binary-label-map`. La extensión multiclase se ejecuta con `--task multiclass`, sin transformar etiquetas.

## Cuatro escenarios

| Escenario | Muestras usadas para ajustar | Uso de validación/test |
|---|---|---|
| Modelo inicial | Solo seed hospitalario | Validación para diagnóstico; test final |
| Federado | Seed más actualizaciones locales sobre pool | Rondas fijadas; test solo al final |
| Centralizado comparable | Seed más las mismas imágenes únicas que recibieron los clientes | Test final con la misma partición |
| Centralizado completo | Seed y todo el pool de entrenamiento disponible | Referencia superior de disponibilidad; test final |

La tabla de resultados debe indicar las imágenes realmente usadas, ya que el muestreo local puede visitar una parte del pool o volver a verla en rondas distintas. Las métricas se calculan sobre un test común. En el escenario binario se reportan balanced accuracy, sensibilidad, especificidad, precision y F1 de la clase positiva (`1`), ROC-AUC y matriz de confusión. La etiqueta positiva queda registrada. En multiclase se mantienen las métricas multiclase, incluido macro F1, y una matriz 7×7.

## Trazabilidad

Cada corrida debe guardar commit Git, dataset/versión, IDs de partición, extractor/dimensión/orden, clasificador/hiperparámetros, scaler, semilla, versiones de paquetes, configuración federada y métricas. Resultados sintéticos de tests no se presentan como resultados HAM10000. No se suben imágenes, modelos grandes, credenciales ni PDFs sin permiso de redistribución.

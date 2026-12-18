# Clientes edge persistentes

## Motivación y alcance

`MobileFleetSimulator` conserva el comportamiento histórico: en cada ronda se
crean muestras transitorias de imágenes, el identificador de cliente describe
la posición dentro de esa ronda y la asignación del muestreador usa las
etiquetas para simular sesgo de clase. No representa a los mismos dispositivos
participando a lo largo del tiempo.

`PersistentMobileFleetSimulator` representa nodos edge duraderos. Asigna un
identificador estable a cada `lesion_id` del pool y entrega al nodo todas las
imágenes de esa lesión. En cada ronda selecciona nodos uniformemente, sin
consultar etiquetas, sin reemplazo dentro de la ronda y con posibilidad de
repetición en rondas posteriores. El calendario se genera a partir de la
semilla y los identificadores, se guarda como CSV con imagen, lesión, cliente
y ronda, y se reutiliza idénticamente para ABCD + GLCM, ResNet18 y fusión.

HAM10000 no permite identificar inequívocamente pacientes. El modelo
experimental adopta explícitamente **un paciente simulado por lesión**. Una
lesión no debe interpretarse como una persona real; varias lesiones de un
mismo paciente no se pueden enlazar con los metadatos disponibles.

La persistencia es necesaria para investigar privacidad hospital-paciente:
permite estudiar qué revela el modelo que el hospital envía repetidamente al
edge y qué revelan las actualizaciones longitudinales del edge al hospital.
Esta simulación todavía ejecuta todos los nodos dentro de un único proceso.
No proporciona aislamiento, transporte, protección criptográfica ni garantías
de privacidad.

## Cohorte y entrenamiento de referencia

| Parámetro | Configuración |
|---|---|
| Tarea y clasificador | Binaria; regresión logística `SGDClassifier` |
| Representaciones | ABCD + GLCM (11), ResNet18 (512) y fusión (523) |
| Particiones | CSV versionado, agrupado por `lesion_id`; 9.928 imágenes totales |
| Seed hospitalario | 486 imágenes |
| Pool | 6.467 imágenes; una población edge por lesión única |
| Validación / test | 989 / 1.986 imágenes |
| Rondas | 10 |
| Nodos seleccionados por ronda | 10, uniformemente sin mirar etiquetas |
| Imágenes locales | Todas las imágenes disponibles de cada lesión; no se fija un tamaño |
| Entrenamiento | 20 épocas iniciales, una época local, `server_lr=0.3` |
| Semilla | `random_state=42` |
| Agregación | Ponderación por número local de muestras (`n_samples`) |

El runner exige que las cachés de características existentes estén disponibles
en modo persistente y aborta si falta alguna; no extrae características en ese
modo. La fusión se concatena en memoria a partir de las cachés handcrafted y
ResNet18, sin reemplazar archivos de caché.

El centralizado equivalente se entrena con la unión exacta de imágenes únicas
entregadas a los clientes durante el calendario completo más las 486 imágenes
del seed hospitalario. Las imágenes de un cliente pueden volver a entrenarse
en rondas posteriores; el conjunto equivalente centralizado cuenta cada
`image_id` una sola vez. Los cuatro escenarios son: seed hospitalario,
federado, centralizado equivalente y centralizado con todo el pool más seed.

### Ponderación

El agregador existente pondera las actualizaciones por el número de imágenes
locales. Se conserva para mantener comparabilidad con el protocolo actual,
aunque las lesiones con más imágenes tengan más peso. Una variante por
investigar daría el mismo peso a cada cliente (media de actualizaciones por
nodo). No se activa en este experimento: cambia el estimador y requiere una
comparación controlada.

## Trazabilidad y mediciones

El artefacto registra para cada actualización la ronda, el ID persistente,
`lesion_id` y todos los `image_id`; también registra población de nodos,
clientes únicos participantes, frecuencia por cliente, distribución de
imágenes por lesión y reparto de etiquetas para análisis offline. Las etiquetas
no entran en la selección. Se cuentan 10 actualizaciones por ronda, una por
cada cliente seleccionado; el volumen de comunicación se estima con los vectores float64 de
coeficientes e intercepto enviados en ambas direcciones; no incluye cabeceras,
cifrado ni transporte.

Los resultados y gráficos del experimento están en
[`../results/persistent_clients_experiment/`](../results/persistent_clients_experiment/README.md).

## Reproducción

Desde la raíz del repositorio y con el entorno Conda `federated-skin-lesion`.
El modo persistente requiere las cachés existentes de ABCD + GLCM y ResNet18.
Si no están presentes o sus manifiestos no son compatibles, el runner se
detiene en lugar de lanzar extracción.

```bash
conda run -n federated-skin-lesion python experiments/run_logistic_extractor_comparison.py \
  --extractors handcrafted deep fusion \
  --backbone resnet18 --preprocessing torchvision --classifier logistic_sgd \
  --partition-file docs/results/reference_experiment/logistic_comparison_partitions.csv \
  --client-mode persistent --device auto --batch-size 32 \
  --rounds 10 --clients 10 --initial-epochs 20 --local-epochs 1 \
  --random-state 42 --task binary

conda run -n federated-skin-lesion python experiments/package_persistent_clients_experiment.py
```

`--samples-per-client` no se usa en modo persistente. El valor `server_lr=0.3`
es el predeterminado del baseline federado. `--client-mode transient` es el
predeterminado para mantener las asignaciones históricas.

## Límites y fase siguiente

El calendario identifica una lesión a través de las rondas, no un paciente
real. Las etiquetas se usan para evaluar distribución y métricas offline,
pero el código del muestreador no las consulta. La selección uniforme tampoco
modela disponibilidad real, desconexiones ni selección informada.

La siguiente fase puede estudiar TEE, cifrado homomórfico, agregación
criptográfica segura y privacidad diferencial, cada una con modelo de amenaza,
coste y métricas propios. Ninguna de esas tecnologías se implementa en esta
rama.

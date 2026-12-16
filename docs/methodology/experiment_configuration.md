# Configuración del experimento de referencia

Este documento describe los valores del runner binario de referencia y cómo se
relacionan con la arquitectura objetivo hospital-edge. La ejecución actual es
una simulación local: los «clientes» son lotes de datos simulados dentro de un
proceso, no usuarios edge persistentes ni hospitales reales.

En las tablas, **predeterminado** se refiere a los valores de
`experiments/run_logistic_extractor_comparison.py`. La clase general
`FederatedExperimentConfig` no es instanciada por este runner y contiene algunos
valores distintos; se señalan donde puedan causar confusión.

## 1. Parámetros de representación y clasificación

| Nombre en código / argumento | Predeterminado | Referencia | Configuración y significado |
|---|---:|---:|---|
| `extractors` / `--extractors` | `handcrafted deep fusion` | Los tres | CLI. Elige la representación fija que alimenta al clasificador. El runner exige los tres extractores en una sola comparación. Implementaciones en `src/federated_skin/vision/extractors.py`. |
| `task` / `--task` | `binary` | `binary` | CLI (`binary` o `multiclass`). Define el número y significado de las clases; multiclase cambia el problema y requiere revisar suficiencia de seed por clase. La referencia usa el mapa binario indicado abajo. |
| `binary_label_map` / `--binary-label-map` | `configs/ham10000_binary_label_map.json` | El mapa del repositorio | CLI. Asigna los diagnósticos HAM10000 a las etiquetas `0`/`1`; `1` agrupa `mel`, `bcc` y `akiec`. Cambiar el archivo cambia las etiquetas aprendidas y las métricas por clase. |
| `feature_extractor` en `FederatedExperimentConfig` | `handcrafted` | No es la fuente usada por el runner | Solo código: `src/federated_skin/config/settings.py`. El runner crea explícitamente ABCD + GLCM, ResNet18 y fusión. |
| `feature_model_type` en `FederatedExperimentConfig` | `linear` | Regresión logística incremental | Solo código: `src/federated_skin/config/settings.py`. En el runner el modelo y agregador lineales se seleccionan directamente; no hay argumento CLI para cambiar el clasificador. |

Los extractores son fijos durante el entrenamiento. Producen 11, 512 y 523
características, respectivamente. Únicamente se entrena y agrega el clasificador
encima de esos vectores. La dimensión y la familia del extractor alteran la
representación que recibe el mismo protocolo de clasificación.

## 2. Particiones de datos: seed, pool, validación y test

| Nombre en código / argumento | Predeterminado | Referencia | Configuración y significado |
|---|---:|---:|---|
| `seed_size` / `--seed-size` | `500` imágenes | `500` solicitadas; `486` obtenidas | CLI. Número objetivo de **imágenes** para el entrenamiento hospitalario inicial. La asignación conserva juntas las imágenes con el mismo `lesion_id`, por lo que el tamaño efectivo es aproximado. Se divide el conjunto train, no el total antes de reservar test y validación. |
| `test_size` / `--test-size` | `0.2` | `0.2` | CLI. Fracción objetivo de la cohorte común que se mantiene para la evaluación final. Lesiones completas se asignan a test. |
| `validation_size` / `--validation-size` | `0.1` | `0.1` | CLI. Fracción objetivo de la cohorte común para diagnóstico del modelo a lo largo de las rondas. No se usa para detener ni elegir rondas en esta referencia. |
| `random_state` / `--random-state` | `42` | `42` | CLI. Controla las particiones, el muestreo de clientes y los clasificadores. Afecta la selección reproducible, no el tamaño solicitado. |

El orden es: separar test del conjunto común; separar validación del resto; y
dividir el train resultante entre seed y pool. La validación se expresa como
fracción de la cohorte completa (el código calcula la fracción relativa después
de retirar test). Todos los cortes se agrupan por `lesion_id`.

En la referencia, la cohorte común tuvo 9.928 imágenes: 1.986 test y 989
validación; las 6.953 restantes formaron train. Ese train se dividió en seed de
486 y pool de 6.467 imágenes. Las 14 imágenes de diferencia respecto al seed
solicitado resultan de mantener las lesiones completas. `seed_size` determina
cuántas imágenes se intentan poner en el seed; `random_state` elige de manera
reproducible qué particiones y grupos se seleccionan. Aumentar el seed deja
menos imágenes en pool; cambiar la semilla puede cambiar ambos tamaños efectivos
por el agrupamiento.

**Seed, clientes e imágenes asignadas son magnitudes distintas.** Seed es un
conjunto de imágenes del entrenamiento inicial del hospital. `clients` es el
número de clientes simulados que participan en cada ronda, no una cuenta de
usuarios únicos y persistentes. `samples_per_client` es el número objetivo de
imágenes distintas asignadas a cada cliente en esa ronda.

## 3. Parámetros de la arquitectura federada

| Nombre en código / argumento | Predeterminado | Referencia | Configuración y significado |
|---|---:|---:|---|
| `rounds` / `--rounds` | `10` | `10` | CLI. Número de ciclos de muestreo local y agregación hospitalaria. Cada ciclo representa una comunicación de ida y vuelta en la arquitectura objetivo. |
| `clients` / `--clients` → `clients_per_round` | `10` | `10` | CLI `--clients`; se pasa como `clients_per_round` a `run_logistic_baselines`. Número de participantes simulados en cada ronda. No establece una población de usuarios únicos entre rondas. |
| `samples_per_client` / `--samples-per-client` | `8` | `8` | CLI. Imágenes distintas asignadas a cada cliente en cada ronda (`images_per_client` en `MobileFleetSimulator`). No son ocho usuarios ni ocho ejemplos únicos a lo largo de todo el experimento. |
| `initial_epochs` / `--initial-epochs` | `20` | `20` | CLI. Pasadas de actualización sobre seed para inicializar el modelo del hospital antes de las rondas. |
| `local_epochs` / `--local-epochs` | `1` | `1` | CLI. Pasadas de actualización local que hace cada cliente simulado antes de devolver el estado del clasificador. |

Con la referencia, cada ronda tiene 10 participantes y hasta 8 imágenes por
participante: **80 asignaciones de imágenes por ronda**. Las imágenes se
muestrean sin reemplazo entre clientes dentro de una misma ronda. Como el pool
vuelve a estar disponible al empezar la ronda siguiente, una imagen puede
repetirse entre rondas. En las diez rondas hay hasta 800 asignaciones; el
historial registra 699 imágenes únicas del pool vistas al concluir. Los
identificadores de cliente se vuelven a generar en cada muestreo; el simulador
no mantiene perfiles de usuarios únicos.

En la arquitectura objetivo, un ciclo representaría clientes edge que calculan
actualizaciones locales con etiquetas confirmadas por profesionales y envían
actualizaciones protegidas al hospital. La ejecución actual solo simula el
muestreo y la actualización: no implementa transporte, nodos aislados ni
protección criptográfica.

## 4. Parámetros internos de agregación y heterogeneidad

Estos controles no tienen argumentos CLI en el runner; este usa los valores
predeterminados de `run_logistic_baselines()` en
`src/federated_skin/federation/logistic_baselines.py`.

| Nombre en código | Predeterminado y referencia | Significado y efecto esperado |
|---|---:|---|
| `class_bias` (configuración general: `client_class_bias`) | `0.6` | Probabilidad de elegir para cada imagen la clase dominante asignada al cliente. Valores más altos generan lotes locales más sesgados y heterogéneos (no-IID); valores menores hacen menos probable esa elección. El dominante se elige entre las etiquetas originales `dx` del pool, antes de mapearlas a las dos clases binarias. |
| `server_lr` | `0.3` | Peso de la actualización agregada frente al estado global anterior. Un valor bajo conserva más del modelo global previo; uno alto incorpora más el promedio de los clientes. |
| `privacy_noise_std` / `noise_std` | `0.0` | Solo configurable desde código: `FederatedExperimentConfig` en `src/federated_skin/config/settings.py` y argumento de `client_update()` en `src/federated_skin/models/feature_models/linear_model.py`. El runner no lo pasa, por lo que se usa cero. Un valor positivo añade ruido gaussiano a coeficientes e intercepto; esto no constituye por sí solo privacidad diferencial. |

Sea \(\theta_t\) el estado global antes de la ronda, y \(\theta_{k,t}\) el
estado completo (coeficientes e intercepto) devuelto por el cliente \(k\),
entrenado localmente desde ese estado. Con \(n_k\) imágenes locales y
\(\eta_s=\texttt{server\_lr}\), el agregador lineal calcula:

\[
\bar{\theta}_t = \sum_{k\in S_t}\frac{n_k}{\sum_{j\in S_t}n_j}\,\theta_{k,t},
\qquad
\theta_{t+1}=(1-\eta_s)\theta_t+\eta_s\bar{\theta}_t.
\]

El código hace esta mezcla por separado para `coef_` e `intercept_` en
`src/federated_skin/federation/aggregation/linear.py`. Por tanto, con `server_lr`
0,3 conserva el 70 % del estado anterior y añade el 30 % de la media ponderada
por imágenes de los estados locales. No promedia deltas explícitos. El agregador
también avanza el contador interno de SGD según el número total de pasos locales
representados en esa ronda.

## 5. Hiperparámetros del clasificador

El clasificador se crea en
`src/federated_skin/models/feature_models/linear_model.py` como
`SGDClassifier(loss="log_loss")`; corresponde a regresión logística
incremental. No se puede cambiar su familia ni sus parámetros desde la CLI del
runner. La tabla refleja los parámetros del estimador registrados en el JSON
del experimento (scikit-learn 1.5.2).
Estos valores controlan la optimización del clasificador inicial del hospital
y las actualizaciones locales que luego se agregan; no modifican las
características ni la infraestructura de clientes.

| Nombre exacto del parámetro | Predeterminado del constructor / referencia | Efecto esperado al cambiarlo |
|---|---:|---|
| `loss` | `log_loss` / igual | Pérdida logística que produce probabilidades/scores binarios; cambiarla altera el objetivo del clasificador. |
| `penalty` | `l2` / igual | Regularización L2; otra penalización cambia qué coeficientes se reducen y cómo. |
| `alpha` | `0.0001` / igual | Intensidad de regularización; mayor valor restringe más los coeficientes. |
| `learning_rate` | `optimal` / igual | Programa adaptativo de la tasa SGD que depende de `alpha` y del contador `t_`. Afecta la magnitud de los pasos. |
| `max_iter` | `1` / igual | Iteraciones de `fit`; el entrenamiento de referencia usa `partial_fit`, de modo que cada llamada hace una pasada y este valor no fija las épocas totales. |
| `tol` | `None` / igual | Tolerancia de parada de `fit`; no se usa como criterio de parada en el bucle explícito de `partial_fit`. |
| `warm_start` | `True` / igual | Conserva parámetros entre llamadas a `fit`; aquí la continuidad de las actualizaciones se realiza con `partial_fit`. |
| `fit_intercept` | `True` / igual | Añade término independiente; por ello los parámetros binarios son dimensión + 1. |
| `random_state` | `42` / igual | Controla la aleatoriedad del estimador; viene del argumento CLI `--random-state`. |
| `shuffle` | `True` / igual | Opción de barajado del estimador. Además, `client_update()` baraja explícitamente el orden de las imágenes locales en cada época. |
| `average` | `False` / igual | No usa el promedio interno de coeficientes de SGD; la combinación entre clientes la hace el agregador federado. |
| `class_weight` | `None` / igual | No repondera clases automáticamente; cambia cómo pesa los errores de clases minoritarias si se configura. |
| `early_stopping` | `False` / igual | Desactiva la parada temprana interna del estimador; las diez rondas son fijas. |
| `validation_fraction` | `0.1` / igual | Fracción reservada por `SGDClassifier` solo para su parada temprana; queda inactiva al ser `early_stopping=False`. No es el `validation_size` externo. |
| `n_iter_no_change` | `5` / igual | Iteraciones sin mejora antes de la parada temprana; queda inactivo en esta ejecución. |
| `epsilon` | `0.1` / igual | Umbral usado por pérdidas como Huber; no afecta a `log_loss`. |
| `eta0` | `0.0` / igual | Tasa inicial para otros programas SGD; el programa `optimal` no la usa como tasa inicial. |
| `power_t` | `0.5` / igual | Exponente del programa `invscaling`; no se usa con `optimal`. |
| `l1_ratio` | `0.15` / igual | Mezcla L1/L2 solo con `penalty="elasticnet"`; no tiene efecto con `l2`. |
| `n_jobs` | `None` / igual | No solicita paralelismo explícito; en este problema binario no aporta paralelismo de clases. |
| `verbose` | `0` / igual | Sin salida de progreso del estimador. |

`initial_epochs` y `local_epochs` no son parámetros del `SGDClassifier`, sino
del protocolo que decide cuántas veces llamar a `partial_fit`. El
`StandardScaler` se ajusta con seed y ese mismo sistema de escala se aplica a
los clientes; el extractor no se ajusta ni se federa.

## 6. Reproducibilidad experimental

Los valores configurables por CLI y sus opciones son los de las tablas
anteriores. El parser y los valores predeterminados están en
`experiments/run_logistic_extractor_comparison.py`; los parámetros internos
`class_bias` y `server_lr` se pasan por código con sus valores predeterminados.
La configuración genérica en `src/federated_skin/config/settings.py` no gobierna
este runner (por ejemplo, declara `rounds=20`, `clients_per_round=30` y
`local_images_per_client=12`).

También declara `image_model_type="cnn"`, `image_input_mode="preprocessed"`,
`image_size=224`, `learning_rate=1e-3` y `batch_size=16`, propios del experimento
con imágenes y CNN; no tienen efecto en este baseline de features. Sus campos
`early_stopping_metric="balanced_accuracy"` y
`early_stopping_patience=5` tampoco se aplican: el runner ejecuta las rondas
fijadas y solo registra validación como diagnóstico. Para este experimento,
`max_iter`, `tol` y parámetros internos de early stopping de SGD tampoco
detienen el bucle de `partial_fit`, como se detalla arriba.

La ejecución de referencia usó el commit
`642afbe95a2d5bd1374b63c18b1547ffbbe6412e`, HAM10000 y la semilla 42. El JSON
adyacente registra versiones de paquetes, dimensiones, mapa de clases,
particiones y parámetros del clasificador. El protocolo reserva lesiones
completas para una única partición; validación es solo diagnóstica y test se
evalúa tras entrenar. La ejecución es determinista en las condiciones
registradas, pero una semilla distinta modifica particiones y muestreos, y una
versión diferente de dependencias o datos puede cambiar los resultados.

## 7. Ejemplos razonados de variación de parámetros

- **Más seed, por ejemplo `--seed-size 1000`:** el modelo hospitalario ve más
  imágenes antes de federar; el pool se reduce y el seed efectivo seguirá
  dependiendo de los grupos de lesiones. Útil para medir cuánto dependen las
  rondas de la calidad del arranque.
- **Más rondas, por ejemplo `--rounds 20`:** duplica las comunicaciones
  simuladas. No garantiza más imágenes únicas, pues cada ronda puede volver a
  tomar imágenes del pool. La validación seguirá siendo un diagnóstico y no
  detendrá el entrenamiento.
- **Más clientes, por ejemplo `--clients 20`:** con ocho muestras cada uno,
  intenta 160 imágenes únicas por ronda. Aumenta participantes y asignaciones,
  no usuarios persistentes; si el pool se agota dentro de una ronda, se
  muestrearán menos.
- **Más ejemplos locales, por ejemplo `--samples-per-client 16`:** con diez
  clientes, intenta 160 imágenes únicas por ronda. Puede dar más datos por
  actualización local y reducir rondas posibles antes de agotar el pool de
  esa ronda.
- **Más heterogeneidad, por ejemplo `class_bias=0.9` en
  `run_logistic_baselines()`:** hace más probable que las muestras de cada
  cliente procedan de su clase dominante. Para probarlo hay que editar el
  código; la CLI no expone este control. Puede dificultar la convergencia
  federada frente a lotes más equilibrados.
- **Menor mezcla del servidor, por ejemplo `server_lr=0.1`:** en cada ronda se
  incorpora el 10 % de la media local ponderada y se conserva el 90 % del estado
  global previo. Una mezcla más alta reacciona más a las actualizaciones de la
  ronda. También requiere editar el código.
- **Cambiar `--random-state 7`:** genera otra selección reproducible de grupos,
  orden de muestreo y aleatoriedad del clasificador. No equivale a reducir
  `--seed-size` ni cambia por sí solo la fracción solicitada para test o
  validación.

Estos ejemplos son hipótesis para experimentos posteriores; no son resultados
de una búsqueda de hiperparámetros.

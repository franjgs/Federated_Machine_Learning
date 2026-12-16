# Selección de clasificadores

La plataforma separa la representación de imagen, el clasificador y la estrategia de entrenamiento. Los valores que aparecen aquí se han leído de los constructores y del runner actuales; no son una búsqueda de hiperparámetros ni una recomendación clínica.

## Clasificador principal: SGDClassifier con pérdida logística

El experimento feature-based ejecutado usa `FederatedLinearModel`, que envuelve `sklearn.linear_model.SGDClassifier`. Es regresión logística optimizada mediante descenso estocástico, con interfaz `partial_fit` para actualizar el mismo modelo por pasadas.

| Parámetro | Valor actual | Significado y razón de uso |
|---|---:|---|
| `loss` | `log_loss` | Pérdida logística; produce el clasificador lineal probabilístico (la evaluación ROC usa `decision_function`). |
| `penalty` | `l2` | Penalización cuadrática para limitar coeficientes grandes. |
| `alpha` | `1e-4` | Intensidad de regularización L2 de scikit-learn. Es un valor de referencia del proyecto, no tomado de los artículos de lesiones citados. |
| `learning_rate` | `optimal` | Calendario adaptativo de scikit-learn. Depende de `alpha` y del contador `t_`; el proyecto persiste ese contador para no reiniciar el calendario al restaurar/agregar. |
| `eta0` | `0.0` (default de sklearn) | Tasa inicial explícita no utilizada por el calendario `optimal`; se guarda en el estado para reproducir la configuración. |
| `power_t` | `0.5` (default de sklearn) | Exponente del calendario `invscaling`; no gobierna la tasa cuando se usa `optimal`. |
| `max_iter` | `1` | Una época por llamada en el protocolo incremental; el entrenamiento repite `partial_fit` explícitamente. En `partial_fit`, cada llamada realiza una pasada y `max_iter` no controla el bucle exterior. |
| `tol` | `None` | Desactiva parada por tolerancia; el número de pasadas/rondas se fija en la configuración del experimento. |
| `fit_intercept` | `True` (default de sklearn) | Ajusta el término independiente. |
| `shuffle` | `True` (default de sklearn) | Baraja muestras durante el ajuste por SGD. |
| `warm_start` | `True` | Conserva los coeficientes para reanudar el ajuste; `partial_fit` ya actualiza el estado incremental. |
| `average` | `False` (default de sklearn) | No promedia pesos de SGD dentro del estimador. |
| `early_stopping` | `False` (default de sklearn) | No crea una validación interna; la selección se mantiene fuera del estimador. |
| `class_weight` | `None` (default de sklearn) | No pondera clases automáticamente; el desequilibrio se trata al reportar métricas, no mediante pesos en este baseline. |
| `epsilon` | `0.1` (default de sklearn) | Parámetro de pérdidas epsilon-insensitive; no interviene en `log_loss`. |
| `l1_ratio` | `0.15` (default de sklearn) | Mezcla elastic-net; no interviene mientras `penalty='l2'`. |
| `n_iter_no_change` | `5` (default de sklearn) | Parada por convergencia asociada a `tol`; sin efecto práctico con `tol=None` y ajuste mediante `partial_fit`. |
| `random_state` | `42` por defecto | Semilla del clasificador cuando no se proporciona otra desde el runner/configuración. |

El `StandardScaler` se ajusta en el conjunto seed y sus medias/escalas se comparten con clientes simulados y escenarios comparables; los otros escenarios no vuelven a ajustarlo.

**Adecuación federada:** es el clasificador más directo para la simulación existente: `partial_fit` admite actualizaciones por cliente y coeficientes/intercepto pueden agregarse con el agregador lineal. La tasa `optimal` añade estado (`t_`), y la política actual de sumar pasos locales al reloj del servidor es una aproximación explícita, no la trayectoria de un SGD centralizado. Eso lo hace adecuado como baseline federado de investigación, no como garantía de convergencia o privacidad.

### Configuración del protocolo, separada del estimador

| Parámetro | Default del runner de comparación | Uso |
|---|---:|---|
| `initial_epochs` | `20` | Pasadas completas sobre seed para inicializar cada escenario. |
| `rounds` | `10` | Rondas federadas; el runner acepta configuración explícita. |
| `clients_per_round` | `10` | Clientes simulados seleccionados en cada ronda. |
| `samples_per_client` | `8` | Imágenes solicitadas por cliente y ronda. |
| `local_epochs` | `1` | Pasadas locales antes de enviar el estado del modelo. |
| `client_class_bias` | `0.6` | Sesgo de clase usado por el simulador para crear clientes no-IID. |
| `server_lr` | `0.3` | Mezcla la media ponderada de parámetros de cliente con los parámetros globales anteriores. No es el `learning_rate` del SGD. |
| `random_state` | `42` | Semilla por defecto de particiones y modelos. |

Estos números son **valores de referencia propios del repositorio**. Los trabajos citados motivan familias de métodos o comparaciones, pero no se copiaron de ellos los valores `alpha`, `server_lr`, rondas, épocas o número de clientes. La tabla de resultados histórica describe un protocolo concreto y no demuestra que sus defaults sean óptimos.

## MLP incremental disponible

`FederatedMLPModel` usa `sklearn.neural_network.MLPClassifier` sobre el mismo vector escalado. No forma parte de la comparación logística binaria registrada.

| Parámetro | Valor actual | Significado |
|---|---:|---|
| `hidden_layer_sizes` | `(64, 32)` | Dos capas ocultas con 64 y 32 unidades; ancho elegido como baseline del proyecto. |
| `activation` | `relu` | Activación de las capas ocultas. |
| `solver` | `sgd` | Permite optimización incremental con `partial_fit`. |
| `learning_rate_init` | `1e-3` | Tasa inicial del optimizador SGD de MLP. |
| `max_iter` | `1` | Se entrena una época por llamada y se repite por `initial_epochs`/`local_epochs`; no decide por sí mismo el total de pasadas. |
| `shuffle` | `True` | Baraja muestras para SGD. |
| `random_state` | `42` por defecto | Semilla para inicialización y barajado de sklearn. |
| `alpha` | `1e-4` (default de sklearn) | Regularización L2 del MLP; el wrapper actual no la expone como argumento. |
| `batch_size` | `auto` (default de sklearn) | Tamaño de minibatch que sklearn deriva del tamaño del conjunto; con `partial_fit` se aplica la semántica de la biblioteca. |
| `learning_rate` | `constant` (default de sklearn) | Mantiene la tasa inicial en el solver `sgd`; `learning_rate_init` sigue siendo el factor efectivo. |
| `momentum` | `0.9` (default de sklearn) | Acumula una fracción del paso anterior para acelerar SGD. |
| `nesterovs_momentum` | `True` (default de sklearn) | Usa la variante Nesterov del momentum. |
| `tol` / `n_iter_no_change` | `1e-4` / `10` (defaults de sklearn) | Parada interna tras falta de mejora; el runner controla pasadas con `partial_fit`, de modo que no equivale a una selección por validación externa. |
| `early_stopping` / `validation_fraction` | `False` / `0.1` (defaults de sklearn) | No se activa la validación interna automática en la configuración actual. |
| `power_t` / `epsilon` | `0.5` / `1e-8` (defaults de sklearn) | `power_t` solo afecta `invscaling`; `epsilon` solo afecta Adam. No gobiernan el MLP con `solver='sgd'`. |

Los demás atributos no fijados por el wrapper permanecen en los defaults de la versión de scikit-learn instalada; no deben confundirse con parámetros deliberadamente seleccionados. `warm_start` no se habilita. La agregación ponderada de pesos está implementada, pero promediar redes neuronales no garantiza equivalencia con entrenamiento centralizado: la asignación de unidades y la heterogeneidad de clientes pueden afectar a la utilidad. Requiere protocolo y evaluación propios antes de usarlo como conclusión del TFG.

## SVM RBF como futura referencia centralizada

La SVM RBF está propuesta, pero no implementada en la comparación actual. No hay hiperparámetros actuales que documentar para el repositorio. Una evaluación futura podría estudiar `C` (margen frente a errores), `gamma` (alcance del kernel), escalado, pesos de clase y selección en validación. Debe declarar la rejilla y el criterio de selección antes de evaluar test.

El `SVC` estándar de scikit-learn no ofrece `partial_fit` ni se puede agregar promediando sus parámetros de forma compatible con la federación actual. Esta línea debe tratarse como comparación centralizada, salvo que el TFG formule e implemente otro método federado con un protocolo separado.

## Valores de la literatura y valores propios

Los artículos de la bibliografía anotada usan clasificadores, representaciones y protocolos distintos. Ninguno proporciona una receta que se haya transferido sin cambios a este baseline. Cuando un valor numérico no aparece de forma explícita en el artículo o en la sección identificada, debe registrarse como **no especificado en la fuente consultada**, no inferirse a partir de resultados o defaults de una biblioteca. Véase la [bibliografía anotada](../references/README.md#referencias-fundamentales).

## Parámetros que podrían investigarse

Mantener la búsqueda en train/validación agrupados por lesión y reservar test para el informe final:

- SGD logístico: `alpha`, calendario (`optimal` frente a `constant`/`invscaling` con una `eta0` declarada), pasadas iniciales/locales, rondas y `server_lr`.
- MLP: cantidad y tamaño de capas, `alpha`, `learning_rate_init`, `momentum`, tamaño de minibatch y pasadas locales; medir por separado la sensibilidad a no-IID y al promedio de parámetros.
- SVM RBF centralizada: `C`, `gamma` y pesos de clase, si se incluye esta extensión.
- Para cada uno: efecto de representación (handcrafted/deep/fusion), semillas o particiones repetidas, coste de cómputo y métricas por clase. No seleccionar con el test.

Los candidatos son preguntas futuras, no cambios requeridos a la plataforma ni tareas que esta revisión haya ejecutado.

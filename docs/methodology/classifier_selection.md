# Selección de clasificadores

La selección del clasificador se mantiene separada de la extracción de características.

## Primera etapa: regresión logística incremental

El primer baseline es el `SGDClassifier` existente con `loss="log_loss"`. Se reutiliza porque permite `partial_fit`, de modo que el mismo clasificador puede entrenarse desde seed, seguir con actualizaciones locales simuladas y agregarse. `StandardScaler` se ajusta solo con datos de entrenamiento; el estado del escalador del modelo global se distribuye igual a todos sus clientes.

La opción actual `learning_rate="optimal"` depende del contador interno `t_`. Cada `partial_fit` incrementa dicho reloj según las muestras procesadas; la tasa óptima decrece al crecer el reloj. Guardar únicamente coeficientes e intercepto y restablecer `t_` al cargar cambiaría la tasa del siguiente paso; por eso el estado serializado incluye `t_` y los parámetros relevantes del optimizador. En cada ronda, los clientes parten del mismo reloj global. Tras agregar sus parámetros, el reloj global avanza por la suma de las muestras procesadas por todos los clientes (incluidas las épocas locales). Es una política explícita para la simulación de ramas paralelas de SGD, no una equivalencia matemática con una única secuencia centralizada; las pruebas cubren persistencia, incremento y efecto sobre la tasa. Debe considerarse al interpretar convergencia.

## Etapas posteriores

- **SVM RBF:** referencia centralizada para capacidad no lineal en features. No se federará porque no ofrece la actualización incremental/agregación compatible del modelo actual.
- **MLP sencillo:** referencia no lineal sobre los mismos vectores. La clase MLP existente permite extender la comparación federada después de estabilizar el protocolo y validar la agregación.

Los hiperparámetros se seleccionarán con train/validación. El test no elige modelo, checkpoint ni parada. Toda comparación declara el extractor, dimensión y normalización.

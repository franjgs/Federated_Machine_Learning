# Hoja de ruta del desarrollo

![Hoja de ruta de desarrollo de la plataforma](figures/development_roadmap.png)

La figura resume la plataforma disponible, las líneas fundamentales de investigación y las extensiones opcionales. La privacidad y la evolución hacia una arquitectura distribuida hospital-edge son objetivos fundamentales, no extensiones; todavía requieren diseño, desarrollo y evaluación.

## Líneas fundamentales pendientes

La plataforma incluye HAM10000, extractores modulares, regresión logística binaria, simulación federada y protocolo experimental. ResNet18 y DenseNet201, con clasificadores centralizados L-BFGS y SVM RBF, ya cuentan con resultados empaquetados en la [comparación configurable](results/configurable_backbones_classifiers.md); la entrada ResNet18/Torchvision/SGD sigue identificada como smoke test. La evaluación federada, la protección de datos/modelos y la comunicación hospital-edge requieren más investigación y desarrollo. La arquitectura actual sigue siendo de un proceso, sin transporte real, agregación segura ni garantías formales de privacidad. Consulta los [requisitos de privacidad](methodology/federated_architecture.md) y los [primeros pasos](../README.md).

## Estado y limitaciones de resultados

- La selección seed/pool ya está corregida y cuenta con pruebas de regresión para tamaños objetivo por debajo y por encima del 50 %.
- Los informes binarios existentes son **históricos**: usaron 6.423 imágenes en seed y 530 en pool pese a solicitar `seed_size=500`. También dependen de una caché handcrafted sin manifiesto y sin registro individual de sus 87 exclusiones. No representan la partición prevista ni son resultados definitivos.
- El smoke test balanceado de 350 imágenes es preliminar e histórico; no refleja la distribución original de HAM10000.
- La comparación de backbones y clasificadores está documentada con tablas por política de umbral, gráficos y manifiesto en el [paquete de resultados](results/backbone_classifier_comparison/README.md). Las cifras siguen siendo de una partición fija y no estiman variabilidad entre semillas ni rendimiento clínico.

Las cifras se conservan para trazabilidad. Los experimentos nuevos deben reutilizar las particiones fijas y producir artefactos independientes de los resultados históricos.

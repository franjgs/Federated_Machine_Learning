# Registro histórico: smoke test configurable (403 imágenes)

Este documento conserva los resultados preliminares del smoke test reducido.
No son resultados de las doce corridas completas y no deben mezclarse con las
tablas del [informe definitivo](configurable_backbones_classifiers.md).

El subconjunto comprendió 403 imágenes agrupadas por `lesion_id`: seed 100,
pool 102, validación 100 y test 101. Se ejecutaron dos rondas, tres clientes y
dos épocas iniciales. La comparación de ResNet18 y DenseNet201 reutilizó los
mismos IDs para las tres representaciones; ABCD y ResNet18 reutilizaron caché,
y DenseNet201 generó 1.920 características. Las cifras de esta tabla son, en
orden, balanced accuracy / macro-F1 / sensibilidad / especificidad / ROC-AUC,
con umbral fijo 0,5.

| Backbone | Extractor | Clasificador | Seed-only | Federado | Centralizado, mismas muestras | Centralizado, todo train |
|---|---|---|---|---|---|---|
| ResNet18 | Handcrafted | logistic_sgd | 0,607 / 0,593 / 0,421 / 0,793 / 0,608 | 0,542 / 0,535 / 0,316 / 0,768 / 0,599 | 0,588 / 0,527 / 0,579 / 0,598 / 0,652 | 0,463 / 0,464 / 0,158 / 0,768 / 0,389 |
| ResNet18 | Deep | logistic_sgd | 0,678 / 0,660 / 0,526 / 0,829 / 0,743 | 0,672 / 0,651 / 0,526 / 0,817 / 0,758 | 0,702 / 0,638 / 0,684 / 0,720 / 0,780 | 0,627 / 0,606 / 0,474 / 0,780 / 0,693 |
| ResNet18 | Fusion | logistic_sgd | 0,698 / 0,671 / 0,579 / 0,817 / 0,779 | 0,730 / 0,700 / 0,632 / 0,829 / 0,782 | 0,702 / 0,638 / 0,684 / 0,720 / 0,772 | 0,639 / 0,573 / 0,632 / 0,646 / 0,660 |
| DenseNet201 | Handcrafted | logistic_sgd | 0,607 / 0,593 / 0,421 / 0,793 / 0,608 | 0,542 / 0,535 / 0,316 / 0,768 / 0,599 | 0,588 / 0,527 / 0,579 / 0,598 / 0,652 | 0,463 / 0,464 / 0,158 / 0,768 / 0,389 |
| DenseNet201 | Deep | logistic_sgd | 0,590 / 0,512 / 0,632 / 0,549 / 0,648 | 0,590 / 0,512 / 0,632 / 0,549 / 0,672 | 0,750 / 0,642 / 0,842 / 0,659 / 0,798 | 0,651 / 0,531 / 0,789 / 0,512 / 0,639 |
| DenseNet201 | Fusion | logistic_sgd | 0,623 / 0,534 / 0,684 / 0,561 / 0,654 | 0,629 / 0,542 / 0,684 / 0,573 / 0,677 | 0,750 / 0,642 / 0,842 / 0,659 / 0,797 | 0,582 / 0,520 / 0,579 / 0,585 / 0,703 |
| DenseNet201 | Handcrafted | logistic_lbfgs | 0,634 / 0,658 / 0,316 / 0,951 / 0,751 | — | 0,587 / 0,603 / 0,211 / 0,963 / 0,786 | 0,563 / 0,569 / 0,211 / 0,915 / 0,763 |
| DenseNet201 | Deep | logistic_lbfgs | 0,611 / 0,611 / 0,368 / 0,854 / 0,780 | — | 0,587 / 0,579 / 0,368 / 0,805 / 0,798 | 0,631 / 0,626 / 0,421 / 0,841 / 0,810 |
| DenseNet201 | Fusion | logistic_lbfgs | 0,611 / 0,611 / 0,368 / 0,854 / 0,780 | — | 0,587 / 0,579 / 0,368 / 0,805 / 0,800 | 0,625 / 0,617 / 0,421 / 0,829 / 0,813 |
| DenseNet201 | Handcrafted | svm_rbf | 0,520 / 0,495 / 0,053 / 0,988 / 0,760 | — | 0,516 / 0,508 / 0,105 / 0,927 / 0,711 | 0,575 / 0,585 / 0,211 / 0,939 / 0,759 |
| DenseNet201 | Deep | svm_rbf | 0,698 / 0,671 / 0,579 / 0,817 / 0,787 | — | 0,672 / 0,651 / 0,526 / 0,817 / 0,807 | 0,605 / 0,603 / 0,368 / 0,841 / 0,836 |
| DenseNet201 | Fusion | svm_rbf | 0,698 / 0,671 / 0,579 / 0,817 / 0,789 | — | 0,672 / 0,651 / 0,526 / 0,817 / 0,808 | 0,605 / 0,603 / 0,368 / 0,841 / 0,837 |

Los guiones indican que no se simuló federación para L-BFGS ni SVM RBF. Las
cifras proceden de una validación reducida de ingeniería, con 101 imágenes de
test; no representan una estimación final ni son comparables directamente con
las tablas de test de 1.986 imágenes. El benchmark separado de extracción en
64 imágenes (batch 16) fue una medición de coste y no un resultado predictivo.

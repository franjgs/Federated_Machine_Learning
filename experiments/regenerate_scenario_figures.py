"""Regenerate scenario-comparison figures from committed result CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from plot_style import EXTRACTOR_NAMES, EXTRACTOR_ORDER, scenario_bar_chart

ROOT = Path(__file__).resolve().parents[1]
FIGURES = (
    ("docs/results/persistent_clients_experiment/metrics.csv", "extractor", "scenario",
     {"deep": "ResNet18"},
     (("balanced_accuracy", "balanced_accuracy.png", "Balanced accuracy en test"),
      ("auc_roc", "roc_auc.png", "ROC-AUC en test"),
      ("macro_f1", "macro_f1.png", "Macro-F1 en test"))),
    ("docs/results/reference_experiment/metrics.csv", "extractor", "scenario",
     {"deep": "ResNet18"},
     (("balanced_accuracy", "balanced_accuracy.png", "Balanced accuracy en test"),
      ("roc_auc", "roc_auc.png", "ROC-AUC en test"))),
)


def main() -> None:
    for relative_csv, category, scenario, labels, charts in FIGURES:
        source = ROOT / relative_csv
        frame = pd.read_csv(source)
        category_labels = {**EXTRACTOR_NAMES, **labels}
        destination = source.parent
        for metric, filename, title in charts:
            scenario_bar_chart(
                frame, category=category, scenario=scenario, value=metric,
                category_order=EXTRACTOR_ORDER, category_labels=category_labels,
                ylabel=metric.replace("_", " "), title=title,
                output=destination / filename,
            )
            print(f"Generada {destination / filename} desde {source}")


if __name__ == "__main__":
    main()

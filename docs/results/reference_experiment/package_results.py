"""Validate and format the saved reference experiment outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
from plot_style import EXTRACTOR_NAMES, EXTRACTOR_ORDER, scenario_bar_chart  # noqa: E402

OUTPUT = Path(__file__).resolve().parent
SCENARIO_NAMES = {
    "initial_seed_only": "Inicial (seed)",
    "federated": "Federado",
    "centralized_same_samples_as_federated": "Centralizado (mismas muestras)",
    "centralized_all_training_data": "Centralizado (todo train)",
}


def main() -> None:
    report = json.loads((OUTPUT / "logistic_extractor_comparison.json").read_text(encoding="utf-8"))
    history = pd.read_csv(OUTPUT / "logistic_validation_history.csv")
    partitions = pd.read_csv(OUTPUT / "logistic_comparison_partitions.csv")

    expected_sizes = report["partition_sizes"]
    actual_sizes = partitions["partition"].value_counts().astype(int).to_dict()
    if actual_sizes != expected_sizes:
        raise ValueError(f"Tamaños de partición distintos del informe: {actual_sizes}")
    if len(partitions) != report["common_image_count"]:
        raise ValueError("La tabla de particiones no cubre toda la cohorte común.")
    lesions = {
        name: set(frame["lesion_id"].astype(str))
        for name, frame in partitions.groupby("partition")
    }
    names = list(lesions)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            if lesions[first] & lesions[second]:
                raise ValueError(f"Solapamiento de lesion_id: {first}/{second}")
    seed_labels = set(partitions.loc[partitions.partition == "seed", "dx"].astype(str))
    expected_labels = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}
    if seed_labels != expected_labels:
        raise ValueError(f"Representación de clases seed incompleta: {seed_labels}")

    rows = []
    for extractor, extractor_result in report["extractors"].items():
        for scenario, metrics in extractor_result["scenarios"]["metrics"].items():
            rows.append(
                {
                    "extractor": extractor,
                    "scenario": SCENARIO_NAMES[scenario],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "sensitivity": metrics["sensitivity"],
                    "specificity": metrics["specificity"],
                    "roc_auc": metrics["auc_roc"],
                }
            )
    pd.DataFrame(rows).to_csv(OUTPUT / "metrics.csv", index=False, float_format="%.6f")

    # Scenario comparisons are rendered from the packaged CSV for consistency.
    saved_metrics = pd.read_csv(OUTPUT / "metrics.csv")
    for metric, filename, title in (
        ("balanced_accuracy", "balanced_accuracy.png", "Balanced accuracy en test"),
        ("roc_auc", "roc_auc.png", "ROC-AUC en test"),
    ):
        scenario_bar_chart(
            saved_metrics, category="extractor", scenario="scenario", value=metric,
            category_order=EXTRACTOR_ORDER, category_labels=EXTRACTOR_NAMES,
            ylabel=metric.replace("_", " "), title=title, output=OUTPUT / filename,
        )

    figure, axis = plt.subplots(figsize=(8, 5))
    for extractor, frame in history.groupby("extractor", sort=False):
        axis.plot(
            frame["round"], frame["validation_balanced_accuracy"],
            marker="o", label=extractor,
        )
    axis.set(
        xlabel="Ronda federada",
        ylabel="Balanced accuracy en validación",
        xticks=sorted(history["round"].unique()),
        title="Evolución de validación por extractor",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT / "validation_by_round.png", dpi=160)
    print(f"Resultados verificados: {len(rows)} filas; particiones sin solapamiento de lesiones.")


if __name__ == "__main__":
    main()

"""Shared visual conventions for scenario-comparison result charts."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

SCENARIO_ORDER = [
    "initial_seed_only",
    "federated",
    "centralized_same_samples_as_federated",
    "centralized_all_training_data",
]
SCENARIO_NAMES = {
    "initial_seed_only": "Hospital inicial",
    "federated": "Federado",
    "centralized_same_samples_as_federated": "Centralizado equivalente",
    "centralized_all_training_data": "Centralizado completo",
}
SCENARIO_COLORS = ["#17365D", "#20A486", "#E69F00", "#78909C"]
EXTRACTOR_ORDER = ["handcrafted", "deep", "fusion"]
EXTRACTOR_NAMES = {"handcrafted": "ABCD + GLCM", "deep": "ResNet18", "fusion": "Fusión"}


def scenario_bar_chart(
    frame: pd.DataFrame,
    *,
    category: str,
    scenario: str,
    value: str,
    category_order: list[str],
    category_labels: dict[str, str],
    ylabel: str,
    title: str,
    output,
) -> None:
    """Draw a grouped bar chart with consistent scenario colors and labels."""
    pivot = frame.pivot(index=category, columns=scenario, values=value)
    pivot = pivot.reindex(index=category_order, columns=SCENARIO_ORDER)
    labels = [category_labels.get(item, item) for item in category_order]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    pivot.plot(kind="bar", ax=ax, color=SCENARIO_COLORS, width=0.78)
    ax.set_xticklabels(labels, rotation=0, ha="center")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend([SCENARIO_NAMES[key] for key in SCENARIO_ORDER], title="Escenario",
              frameon=False, ncol=2, loc="upper left")
    for container in ax.containers:
        labels = [f"{bar.get_height():.3f}" if bar.get_height() == bar.get_height() else ""
                  for bar in container]
        ax.bar_label(container, labels=labels, padding=2, fontsize=8, rotation=0)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


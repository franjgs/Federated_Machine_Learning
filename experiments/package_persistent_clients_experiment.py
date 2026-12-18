"""Package the completed persistent-client run without extracting or training."""

from __future__ import annotations

import json
import hashlib
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from federated_skin.config.paths import ARTIFACTS_DIR  # noqa: E402
from plot_style import EXTRACTOR_NAMES, EXTRACTOR_ORDER, scenario_bar_chart  # noqa: E402

SOURCE = ARTIFACTS_DIR / "persistent_clients_experiment"
DEST = ROOT / "docs/results/persistent_clients_experiment"
STEM = "resnet18_torchvision_logistic_sgd_persistent"
PARTITIONS = ROOT / "docs/results/reference_experiment/logistic_comparison_partitions.csv"
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "sensitivity", "specificity",
           "precision", "f1", "auc_roc", "pr_auc")
SCENARIOS = ("initial_seed_only", "federated", "centralized_same_samples_as_federated",
             "centralized_all_training_data")


def main() -> None:
    result_path = SOURCE / f"{STEM}.json"
    calendar_path = SOURCE / "persistent_participation_calendar.csv"
    history_path = SOURCE / f"{STEM}_validation_history.csv"
    if not result_path.exists() or not calendar_path.exists() or not history_path.exists():
        raise FileNotFoundError("Run the persistent-client reference experiment before packaging results.")
    report = json.loads(result_path.read_text(encoding="utf-8"))
    if report.get("client_mode") != "persistent" or report.get("task") != "binary":
        raise ValueError("Source result is not the binary persistent-client experiment.")
    if report.get("partition_sizes") != {"seed": 486, "pool": 6467, "validation": 989, "test": 1986}:
        raise ValueError("Source result does not use the fixed reference partitions.")
    DEST.mkdir(parents=True, exist_ok=True)
    shutil.copy2(calendar_path, DEST / "participation_calendar.csv")
    sha256 = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "source_commit": report.get("git_commit"),
        "source_worktree_included_uncommitted_feature_branch_changes": True,
        "partition_file": str(PARTITIONS.relative_to(ROOT)),
        "partition_sha256": sha256(PARTITIONS),
        "participation_calendar_sha256": sha256(DEST / "participation_calendar.csv"),
        "task": report["task"],
        "client_mode": report["client_mode"],
        "backbone": report["backbone"],
        "preprocessing": report["preprocessing"],
        "classifier": report["classifier"],
        "random_state": report["random_state"],
        "partition_sizes": report["partition_sizes"],
        "federated_config": report["federated_config"],
        "cache_trace": report["cache_trace"],
        "failure_counts_by_extractor": report["failure_counts_by_extractor"],
        "software_versions": report["software_versions"],
        "requested_device": report["requested_device"],
    }
    (DEST / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metric_rows = []
    persistent_summaries = {}
    dimensions = {}
    for extractor, payload in report["extractors"].items():
        dimensions[extractor] = int(payload["dimension"])
        persistent_summaries[extractor] = payload["scenarios"]["persistent_participation"]
        for scenario in SCENARIOS:
            metrics = payload["scenarios"]["metrics"][scenario]
            for metric in METRICS:
                metric_rows.append({"extractor": extractor, "dimension": dimensions[extractor],
                                    "scenario": scenario, "metric": metric, "value": metrics.get(metric)})
    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(DEST / "metrics_long.csv", index=False)
    table = metrics_frame.pivot_table(index=["extractor", "dimension", "scenario"],
                                      columns="metric", values="value", aggfunc="first").reset_index()
    table.to_csv(DEST / "metrics.csv", index=False)
    summary_json = json.dumps(persistent_summaries, indent=2, ensure_ascii=False)
    (DEST / "participation_summary_by_extractor.json").write_text(summary_json, encoding="utf-8")
    # Keep the original package name as an alias for consumers of the first draft.
    (DEST / "participation_summary.json").write_text(summary_json, encoding="utf-8")
    resources = [{"extractor": extractor, "dimension": dimensions[extractor],
                  "updates": stats["federated_updates"],
                  "estimated_bytes_per_update_bidirectional": stats[
                      "estimated_communication_bytes_per_update_bidirectional"],
                  "estimated_communication_bytes_total": stats["estimated_communication_bytes_total"],
                  "unique_pool_images_used": stats["unique_pool_images_used"],
                  "unique_participating_clients": stats["unique_participating_clients"]}
                 for extractor, stats in persistent_summaries.items()]
    pd.DataFrame(resources).to_csv(DEST / "communication_estimates.csv", index=False)

    partitions = pd.read_csv(PARTITIONS, dtype={"image_id": str, "lesion_id": str, "dx": str,
                                                "partition": str})
    pool = partitions[partitions.partition == "pool"].copy()
    calendar = pd.read_csv(DEST / "participation_calendar.csv", dtype={"lesion_id": str})
    round_counts = calendar.groupby("client_id").size().to_dict()
    per_lesion = pool.groupby("lesion_id", sort=True).agg(
        image_count=("image_id", "size"), image_ids=("image_id", lambda values: json.dumps(values.tolist())),
        offline_dx_counts=("dx", lambda values: json.dumps(values.astype(str).value_counts().sort_index().to_dict())),
    ).reset_index()
    per_lesion.insert(0, "client_id", range(len(per_lesion)))
    per_lesion["participation_rounds"] = per_lesion.client_id.map(round_counts).fillna(0).astype(int)
    per_lesion.to_csv(DEST / "client_population_offline.csv", index=False)

    # Render the saved metrics CSV with shared scenario ordering and palette.
    saved_metrics = pd.read_csv(DEST / "metrics.csv")
    for metric, filename, title in (("balanced_accuracy", "balanced_accuracy.png", "Balanced accuracy en test"),
                                    ("auc_roc", "roc_auc.png", "ROC-AUC en test"),
                                    ("macro_f1", "macro_f1.png", "Macro-F1 en test")):
        scenario_bar_chart(saved_metrics, category="extractor", scenario="scenario", value=metric,
                           category_order=EXTRACTOR_ORDER, category_labels=EXTRACTOR_NAMES,
                           ylabel=metric.replace("_", " "), title=title, output=DEST / filename)

    history = pd.read_csv(history_path)
    fig, ax = plt.subplots(figsize=(9, 5))
    for extractor, group in history.groupby("extractor"):
        ax.plot(group["round"], group["validation_balanced_accuracy"], marker="o",
                label=EXTRACTOR_NAMES.get(extractor, extractor))
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Ronda federada")
    ax.set_ylabel("Balanced accuracy de validación")
    ax.set_ylim(0, 1)
    ax.set_title("Evolución de validación, clientes persistentes")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DEST / "federated_validation.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(per_lesion.image_count, bins=range(1, int(per_lesion.image_count.max()) + 2),
                 align="left", rwidth=0.8)
    axes[0].set_xlabel("Imágenes del pool por lesión/nodo")
    axes[0].set_ylabel("Número de nodos")
    axes[0].set_title("Tamaño local de datos")
    axes[1].hist(per_lesion.participation_rounds, bins=range(0, 12), align="left", rwidth=0.8)
    axes[1].set_xlabel("Rondas participadas")
    axes[1].set_ylabel("Número de nodos")
    axes[1].set_title("Frecuencia de participación")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(DEST / "client_distribution.png", dpi=160)
    plt.close(fig)
    print(f"Empaquetados {len(report['extractors'])} extractores y {len(metrics_frame)} filas métricas.")


if __name__ == "__main__":
    main()

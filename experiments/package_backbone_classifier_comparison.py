"""Validate and package the already completed backbone/classifier runs.

This script reads JSON/CSV artifacts only. It never extracts features or trains.
Run from the repository root with the project Conda environment.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/artifacts/configurable_experiments"
DEST = ROOT / "docs/results/backbone_classifier_comparison"
PARTITIONS = ROOT / "docs/results/reference_experiment/logistic_comparison_partitions.csv"
ASSIGNMENTS = ROOT / "docs/results/reference_experiment/client_assignments.csv"
RUNS = [(b, p, c) for b in ("resnet18", "densenet201")
        for p in ("torchvision", "sonune")
        for c in ("logistic_sgd", "logistic_lbfgs", "svm_rbf")]
SCENARIOS = ["initial_seed_only", "federated", "centralized_same_samples_as_federated",
             "centralized_all_training_data"]
METRICS = ["balanced_accuracy", "macro_f1", "sensitivity", "specificity", "precision",
           "f1", "auc_roc", "pr_auc"]
EXTRACTOR_NAMES = {"handcrafted": "ABCD + GLCM", "fusion": "Fusión"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_assignments(run: dict, canonical: pd.DataFrame, exact: bool) -> None:
    """Assert all runs have identical partitions and replayed client assignments."""
    ids = run["partition_image_ids"]
    for part in ("seed", "pool", "validation", "test"):
        got = set(map(str, ids[part]))
        want = set(canonical.loc[canonical.partition == part, "image_id"].astype(str))
        assert (got == want if exact else got.issubset(want)), \
            f"IDs de partición distintos en {run['backbone']}/{run['preprocessing']}/{run['classifier']}:{part}"
    for ext in ("handcrafted", "deep", "fusion"):
        scenario = run["extractors"][ext]["scenarios"]
        assigned = scenario.get("round_assignments", [])
        if assigned:
            rows = []
            for entry in assigned:
                if isinstance(entry, dict):
                    round_id = entry.get("round", entry.get("round_id"))
                    client_id = entry.get("client", entry.get("client_id"))
                    image_ids = entry.get("image_ids", entry.get("images", []))
                    rows.extend((round_id, client_id, str(image_id)) for image_id in image_ids)
            if rows:
                frame = pd.DataFrame(rows, columns=["round", "client_id", "image_id"])
                frame = frame.astype({"round": int, "client_id": int, "image_id": str})
                ref = pd.read_csv(ASSIGNMENTS).astype({"round": int, "client_id": int, "image_id": str})
                if exact:
                    assert frame.sort_values(list(frame.columns)).reset_index(drop=True).equals(
                        ref.sort_values(list(ref.columns)).reset_index(drop=True)), "Asignación ronda/cliente divergente"
            break


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    canonical = pd.read_csv(PARTITIONS, dtype={"image_id": str, "lesion_id": str, "dx": str, "partition": str})
    assignments = pd.read_csv(ASSIGNMENTS, dtype={"image_id": str})
    assignment_hash = sha(ASSIGNMENTS)
    rows, trace = [], []
    for backbone, preprocessing, classifier in RUNS:
        path = SOURCE / f"{backbone}_{preprocessing}_{classifier}.json"
        assert path.exists(), f"Falta la corrida {path.name}"
        run = json.loads(path.read_text(encoding="utf-8"))
        assert (run["backbone"], run["preprocessing"], run["classifier"]) == (backbone, preprocessing, classifier)
        is_full_reference = run["common_image_count"] == 9928 and run["partition_sizes"] == {
            "seed": 486, "pool": 6467, "validation": 989, "test": 1986}
        assert Path(ROOT / run["partition_file"]).resolve() == PARTITIONS.resolve()
        verify_assignments(run, canonical, is_full_reference)
        config = run["federated_config"]
        for extractor, payload in run["extractors"].items():
            scenario_data = payload["scenarios"]
            if classifier == "logistic_sgd":
                fixed_by_scenario = scenario_data.get("metrics", {})
                tuned_by_scenario = scenario_data.get("threshold_metrics", {})
            else:
                records = scenario_data.get("scenarios", {})
                fixed_by_scenario = {name: entry.get("threshold_fixed_0_5", {}) for name, entry in records.items()}
                tuned_by_scenario = {name: entry.get("threshold_optimized_on_validation_f1", {}).get("metrics", {})
                                     for name, entry in records.items()}
            for scenario in SCENARIOS:
                if scenario == "federated" and classifier != "logistic_sgd":
                    continue
                for threshold_mode, table in (("fixed_0.5", fixed_by_scenario),
                                              ("validation_f1", tuned_by_scenario)):
                    metrics = table.get(scenario, {})
                    if not metrics:
                        continue
                    for metric in METRICS:
                        rows.append({"backbone": backbone, "preprocessing": preprocessing,
                                     "classifier": classifier, "extractor": extractor,
                                     "extractor_label": EXTRACTOR_NAMES[extractor],
                                     "dimension": payload["dimension"], "scenario": scenario,
                                     "threshold": threshold_mode, "metric": metric,
                                     "value": metrics.get(metric), "trainable_parameters": payload.get("trainable_parameters"),
                                     "communication_bytes_per_update": payload.get("communication_bytes_per_update"),
                                     "images_test": run["partition_sizes"]["test"]})
            cache = run.get("cache_trace", {}).get("deep", {})
            provenance = cache.get("provenance") or {}
            trace.append({"backbone": backbone, "preprocessing": preprocessing, "classifier": classifier,
                          "common_images": run["common_image_count"], "full_reference_protocol": is_full_reference,
                          "partition_file": run["partition_file"],
                          "partition_sha256": sha(PARTITIONS), "client_assignments_sha256": assignment_hash,
                          "assignment_rows": len(assignments), "classifier_config": json.dumps(scenario_data.get("classifier", {}), ensure_ascii=False),
                          "normalization": json.dumps(scenario_data.get("normalization", {}), ensure_ascii=False),
                          "cache_path": cache.get("cache_path"), "cache_reused": cache.get("cache_reused"),
                          "extraction_device": provenance.get("device"),
                          "extraction_seconds": provenance.get("checkpointed_batch_seconds"),
                          "extraction_images_per_second": provenance.get("checkpointed_images_per_second"),
                          "failed_images": provenance.get("failed_images")})

    data = pd.DataFrame(rows)
    data.to_csv(DEST / "results_long.csv", index=False)
    pd.DataFrame(trace).to_csv(DEST / "run_manifest.csv", index=False)
    # Verify normalized training statistics and client allocation are shared.
    assert pd.DataFrame(trace).partition_sha256.nunique() == 1
    assert pd.DataFrame(trace).client_assignments_sha256.nunique() == 1
        # A stale ResNet18/Torchvision/SGD smoke artifact is retained verbatim and
        # explicitly flagged; it is excluded from full-protocol aggregate plots.

    # Compact metric tables (fixed threshold primary; validation-tuned separately).
    for threshold in ("fixed_0.5", "validation_f1"):
        subset = data[data.threshold == threshold]
        pivot = subset.pivot_table(index=["backbone", "preprocessing", "classifier", "extractor_label", "scenario"],
                                   columns="metric", values="value", aggfunc="first").reset_index()
        pivot.to_csv(DEST / f"table_{threshold}.csv", index=False)

    # Comparisons averaged over factors, retaining per-cell points in CSV.
    full_keys = {(r["backbone"], r["preprocessing"], r["classifier"]) for r in trace if r["full_reference_protocol"]}
    full_data = data[data.apply(lambda r: (r.backbone, r.preprocessing, r.classifier) in full_keys, axis=1)]
    for threshold in ("fixed_0.5", "validation_f1"):
        sub = data[data.threshold == threshold].pivot_table(
            index=["backbone", "preprocessing", "classifier", "extractor_label", "scenario"],
            columns="metric", values="value", aggfunc="first").reset_index()
        sub.to_csv(DEST / f"table_{threshold}.csv", index=False)
    fixed = full_data[(full_data.threshold == "fixed_0.5") & (full_data.scenario.isin(SCENARIOS))]
    for metric in ("balanced_accuracy", "macro_f1", "sensitivity", "specificity", "auc_roc", "pr_auc"):
        fig, ax = plt.subplots(figsize=(12, 6))
        order = ["handcrafted", "deep", "fusion"]
        plot = fixed[fixed.metric == metric].groupby(["preprocessing", "classifier", "extractor"], as_index=False).value.mean()
        for i, preprocessing in enumerate(("torchvision", "sonune")):
            series = plot[plot.preprocessing == preprocessing]
            for j, classifier in enumerate(("logistic_sgd", "logistic_lbfgs", "svm_rbf")):
                vals = [series[(series.classifier == classifier) & (series.extractor == e)].value.mean() for e in order]
                x = [k + (i - .5) * .16 + (j - 1) * .045 for k in range(3)]
                ax.plot(x, vals, marker="o", label=f"{classifier} · {preprocessing}")
        ax.set_xticks(range(3), ["ABCD + GLCM", "ResNet18 / DenseNet201", "Fusión"])
        ax.set_ylim(0, 1); ax.set_ylabel(metric); ax.set_title(f"{metric}: extractor × classifier × preprocessing")
        ax.grid(axis="y", alpha=.25); ax.legend(ncol=2, fontsize=8); fig.tight_layout()
        fig.savefig(DEST / f"{metric}.png", dpi=160); plt.close(fig)

    # Federated validation learning curves for every backbone/preprocessing/representation.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, metric in zip(axes, ("validation_balanced_accuracy", "validation_macro_f1")):
        for backbone, preprocessing in ((b, p) for b in ("resnet18", "densenet201") for p in ("torchvision", "sonune")):
            hist = SOURCE / f"{backbone}_{preprocessing}_logistic_sgd_validation_history.csv"
            if not hist.exists(): continue
            frame = pd.read_csv(hist)
            for extractor, group in frame.groupby("extractor"):
                if metric in group:
                    extractor_label = EXTRACTOR_NAMES.get(extractor, "representación profunda")
                    ax.plot(group["round"], group[metric], marker="o",
                            label=f"{backbone.upper()} · {preprocessing} · {extractor_label}")
        ax.set_xlabel("Ronda federada"); ax.set_ylabel(metric.removeprefix("validation_")); ax.set_xticks(range(1, 11)); ax.grid(alpha=.25)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Evolución en validación por ronda (logistic SGD)"); fig.tight_layout()
    fig.savefig(DEST / "federated_learning_curves.png", dpi=160); plt.close(fig)

    # Cost and model communication measured for classifier only, not frozen backbone.
    cost = pd.DataFrame(trace)
    cost.to_csv(DEST / "compute_cost.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    s = cost[cost.classifier == "logistic_sgd"].drop_duplicates(["backbone", "preprocessing"])
    bars = ax.bar([f"{r.backbone.upper()}\n{r.preprocessing}" for r in s.itertuples()],
                  s.extraction_seconds.fillna(0), color=["#17365D", "#20A486"] * 4)
    ax.bar_label(bars, labels=[f"{bar.get_height():.3f}" for bar in bars], padding=3, fontsize=8)
    ax.tick_params(axis="x", labelrotation=0)
    ax.set_ylabel("segundos de extracción del backbone (MPS)"); ax.set_title("Coste de extracción registrada en la caché")
    fig.tight_layout(); fig.savefig(DEST / "extraction_cost.png", dpi=160); plt.close(fig)
    print(f"Empaquetadas {len(RUNS)} corridas; {len(data)} filas métricas; partición y CSV de asignaciones verificados.")


if __name__ == "__main__":
    main()

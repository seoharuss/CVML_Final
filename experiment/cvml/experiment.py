"""Train/validation-only selection followed by locked, held-out evaluation."""
import copy
import itertools
import json
import os

import numpy as np

from .classifier import background_covariance, fit_head, predict_head, rotate_covariance
from .common import ROOT, digest_file, hash_json, resolve_path, write_json, write_npz
from .evaluation import (METRICS, PREDICTION_FIELDS, SOURCE_FIELDS, bootstrap_scores, eligibility_rows,
                         metrics_from_scores, prediction_rows, source_rows, source_scores,
                         validation_score, write_csv)
from .experiment_config import experiment_settings
from .features import extract_features, family_features
from .views import pilot_subset, read_manifests

METHODS = {
    "cls_original": ("cls", False, True),
    "global_original": ("global", False, True),
    "fg_original": ("foreground", True, True),
    "fg_augmentation": ("foreground", True, False),
    "fg_covariance": ("foreground", True, False),
    "fg_rotated": ("foreground", True, False),
}


def _check_snapshot(run):
    hashes = json.loads((run.path / "code_manifest.json").read_text())
    for relative, expected in hashes.items():
        if relative.startswith("cvml/") and (digest_file(ROOT / relative) != expected
                or digest_file(run.path / "code" / relative) != expected):
            raise ValueError("Experiment code changed during this batch; use a separate checkout for edits")


def _dataset_artifacts(run, seed, split, cache, references):
    ids = [source["source_id"] for source in cache["sources"]]
    identity = hash_json({"ids": ids, "eligible": cache["eligible"].tolist(),
                          "patches": cache["patch_counts"].tolist()})
    if split in references and references[split] != identity:
        raise ValueError("Eligibility or source order changed between seeds")
    references[split] = identity
    fields = ("source_id", "class_id", "class_name", "eligible", "patch_count", "foreground_pixels")
    write_csv(run.path / "artifacts" / f"eligibility_{split}.csv", eligibility_rows(cache["sources"], cache), fields)
    counts = {}
    for source, eligible in zip(cache["sources"], cache["eligible"]):
        row = counts.setdefault(source["class_id"], {"class_id": source["class_id"],
            "class_name": source["class_name"], "total_sources": 0, "eligible_sources": 0, "excluded_sources": 0})
        row["total_sources"] += 1
        row["eligible_sources"] += int(eligible)
        row["excluded_sources"] += int(not eligible)
    write_csv(run.path / "artifacts" / f"eligibility_counts_{split}.csv",
              (counts[label] for label in sorted(counts)),
              ("class_id", "class_name", "total_sources", "eligible_sources", "excluded_sources"))

    def plan_rows():
        for index, source in enumerate(cache["sources"]):
            views = len(cache["plan"][index]) + 1
            for view in range(views):
                yield {"source_id": source["source_id"], "view": view,
                       "pair_id": "" if view == 0 else (view - 1) // 2,
                       "pair_member": "" if view == 0 else (view - 1) % 2,
                       "donor_id": "" if view == 0 else cache["plan"][index][view - 1],
                       "augmented_fg_occurrence_weight": 1 / views if cache["eligible"][index] else 0}
    write_csv(run.path / "artifacts" / f"donor_plan_{seed}_{split}.csv", plan_rows(),
              ("source_id", "view", "pair_id", "pair_member", "donor_id", "augmented_fg_occurrence_weight"))
    write_json(run.path / "artifacts" / f"features_{seed}_{split}.json",
               {"cache_key": cache["key"], "cache_path": cache["path"], "reused": cache["reused"],
                "metadata": cache["metadata"]})


def _fit_candidates(method, train, val, covariance, radii, lambdas, seed, classes, settings,
                    device, cache_root, records):
    family, foreground, original_only = METHODS[method]
    x, y, _ = family_features(train, family, foreground, original_only)
    val_x, val_y, _ = family_features(val, family, foreground)
    fingerprint = hash_json({"cache": train["key"], "family": family,
                             "foreground_only": foreground, "original_only": original_only})
    best = None
    for radius in radii:
        for regularization in lambdas:
            print(f"fit seed={seed} method={method} norm={radius:g} lambda={regularization:g}", flush=True)
            head = fit_head(x, y, classes, radius, regularization, covariance, (seed + 17) % 2**32,
                            settings, device, cache_root, fingerprint)
            prediction = predict_head(head, val_x, val_y, device)
            metrics = metrics_from_scores(source_scores(prediction), val_y, classes)
            score = validation_score(prediction, val_y, classes)
            record = {"seed": seed, "method": method, "radius": radius, "lambda": regularization,
                      "validation_score": score, "train_sources": len(y),
                      "train_occurrences": int(np.prod(x.shape[:2])), "head_cache_key": head["key"],
                      **metrics, **{key: head["info"][key] for key in
                                    ("objective", "cross_entropy", "penalty", "iterations", "evaluations",
                                     "gradient_max", "iteration_limit_reached", "seconds", "reused")}}
            records.append(record)
            # Ascending grids + strict improvement give deterministic smaller-norm/lambda ties.
            if best is None or score > best["selection"]["validation_score"] + 1e-12:
                best = {"head": head, "selection": record}
    if best is None:
        raise ValueError("Empty classifier selection grid")
    return best


def _aggregate_populations(populations, classes, settings):
    aggregated, comparisons = {}, {}
    for (split, method), entries in populations.items():
        reference = entries[0]
        if any(entry["ids"] != reference["ids"] or not np.array_equal(entry["labels"], reference["labels"])
               for entry in entries[1:]):
            raise ValueError("Seed aggregation cannot treat different sources as independent")
        scores = np.stack([entry["scores"] for entry in entries]).mean(0)
        per_seed = [metrics_from_scores(entry["scores"], entry["labels"], classes) for entry in entries]
        intervals = bootstrap_scores(scores, reference["labels"], classes, settings["bootstrap_samples"],
                                      settings["bootstrap_confidence"], 7193)
        aggregated.setdefault(split, {})[method] = {
            "population": "common_foreground" if METHODS[method][1] else "full",
            "sources": len(scores), "seed_count": len(entries), "metrics": metrics_from_scores(scores, reference["labels"], classes),
            "source_bootstrap_ci": intervals,
            "seed_std": {name: float(np.std([row[name] for row in per_seed], ddof=1)) if len(entries) > 1 else 0.0
                         for name in METRICS}}
    for split in sorted({split for split, _ in populations}):
        comparisons[split] = {}
        for first, second in (("fg_covariance", "fg_augmentation"), ("fg_rotated", "fg_augmentation"),
                              ("fg_covariance", "fg_rotated")):
            a, b = populations[(split, first)], populations[(split, second)]
            if len(a) != len(b) or any(x["ids"] != y["ids"] or x["seed"] != y["seed"] for x, y in zip(a, b)):
                raise ValueError("Paired comparisons require identical source/seed populations")
            difference = np.stack([x["scores"] - y["scores"] for x, y in zip(a, b)]).mean(0)
            comparisons[split][first + "_minus_" + second] = {
                "difference": metrics_from_scores(difference, a[0]["labels"], classes),
                "source_bootstrap_ci": bootstrap_scores(difference, a[0]["labels"], classes,
                    settings["bootstrap_samples"], settings["bootstrap_confidence"], 8059)}
    return aggregated, comparisons


def execute_experiment(config, run, device, settings, sources, donors, classes,
                       manifest_fingerprint, model, weights_sha256, feature_dim=384):
    """The prepared-data entry point is also exercised by tiny CPU integration fixtures."""
    _check_snapshot(run)
    sources = copy.deepcopy(sources)
    if settings["mode"] == "pilot":
        sources["train"] = pilot_subset(sources["train"], 2)
        sources["val"] = pilot_subset(sources["val"], 1)
    class_count = len(classes)
    base = {"kind": "background_robustness_experiment", "mode": settings["mode"],
            "manifest_fingerprint": manifest_fingerprint, "weights_sha256": weights_sha256,
            "backbone_trained": False, "annotation_assisted": True, "metric_units": "fraction"}
    write_json(run.path / "artifacts/resolved_experiment.json", settings)
    references, feature_caches, selected, covariance_reports, candidates = {}, {}, {}, {}, []
    head_root = resolve_path(config["paths"]["cache"]) / "classifiers"

    def features(split, seed):
        _check_snapshot(run)
        run.result({**base, "complete": False, "phase": "features", "split": split, "seed": seed})
        cache = extract_features(config, settings, model, device, sources[split], donors[split], split, seed,
                                  manifest_fingerprint, weights_sha256, run, feature_dim)
        _dataset_artifacts(run, seed, split, cache, references)
        labels = np.asarray([source["class_id"] for source in cache["sources"]])
        counts = np.bincount(labels[cache["eligible"]], minlength=class_count)
        if len(counts) != class_count or not np.all(counts):
            raise ValueError(f"Every class needs valid foreground sources in {split}; eligible counts: {counts.tolist()}")
        return cache

    # All seeds finish validation selection before ANY final-test feature extraction.
    for seed in settings["seeds"]:
        train, val = features("train", seed), features("val", seed)
        feature_caches[seed] = {"train": train, "val": val}
        foreground, _, _ = family_features(train, "foreground", True)
        covariance = background_covariance(foreground)
        rotated, q, report = rotate_covariance(covariance, (seed + 1009) % 2**32)
        report.update(training_sources=len(foreground), background_pairs=settings["background_pairs"],
                      formula="sum(delta delta^T)/(2*N*R); no global mean subtraction")
        covariance_reports[str(seed)] = report
        write_npz(run.path / "artifacts" / f"covariance_{seed}.npz", C_bg=covariance, C_rotated=rotated, Q=q,
                   eigenvalues=np.asarray(report["eigenvalues"]))
        write_json(run.path / "artifacts" / f"covariance_{seed}.json", report)
        run.result({**base, "complete": False, "phase": "validation_selection", "seed": seed})
        selected[seed] = {}
        for method in ("cls_original", "global_original", "fg_original", "fg_augmentation"):
            selected[seed][method] = _fit_candidates(method, train, val, None, settings["head_norms"], [0.0],
                seed, class_count, settings, device, head_root, candidates)
        radius = selected[seed]["fg_augmentation"]["selection"]["radius"]
        for method, matrix in (("fg_covariance", covariance), ("fg_rotated", rotated)):
            selected[seed][method] = _fit_candidates(method, train, val, matrix, [radius], settings["lambdas"],
                seed, class_count, settings, device, head_root, candidates)
        for method, entry in selected[seed].items():
            path = run.path / "results" / f"seed_{seed}" / "heads" / (method + ".npz")
            write_npz(path, weight=entry["head"]["weight"], bias=entry["head"]["bias"])
            entry["selection"] = {**entry["selection"], "selected_head": path.relative_to(run.path).as_posix(),
                                  "selected_head_sha256": digest_file(path)}
    _check_snapshot(run)
    write_csv(run.path / "results/validation_grid.csv", candidates, list(candidates[0]))
    lock = {"version": 1, "selection_rule": settings["selection_metric"], "test_seen_during_selection": False,
            "manifest_fingerprint": manifest_fingerprint, "settings_sha256": hash_json(settings),
            "seeds": {str(seed): {method: entry["selection"] for method, entry in methods.items()}
                      for seed, methods in selected.items()}}
    lock_path = run.path / "artifacts/selection_lock.json"
    write_json(lock_path, lock)
    lock_sha = digest_file(lock_path)
    run.event("selection_locked", sha256=lock_sha, seeds=settings["seeds"], test_seen=False)

    populations, metric_rows, class_rows = {}, [], []
    for seed in settings["seeds"]:
        splits = ["val"] if settings["mode"] == "pilot" else ["val", "test"]
        for split in splits:
            _check_snapshot(run)
            if digest_file(lock_path) != lock_sha:
                raise ValueError("Selection lock changed after validation")
            if split == "test":
                run.event("test_phase_started", seed=seed, selection_lock_sha256=lock_sha)
                cache = features("test", seed)
            else:
                cache = feature_caches[seed]["val"]
            run.result({**base, "complete": False, "phase": "evaluation", "split": split, "seed": seed})
            prediction_generators, source_generators = [], []
            for method, (family, foreground_only, _) in METHODS.items():
                entry = selected[seed][method]
                head_path = run.path / entry["selection"]["selected_head"]
                if digest_file(head_path) != entry["selection"]["selected_head_sha256"]:
                    raise ValueError("Selected classifier changed after validation")
                x, y, indices = family_features(cache, family, foreground_only)
                prediction = predict_head(entry["head"], x, y, device)
                scores = source_scores(prediction)
                metrics = metrics_from_scores(scores, y, class_count)
                intervals = bootstrap_scores(scores, y, class_count, settings["bootstrap_samples"],
                                               settings["bootstrap_confidence"], (seed + 1729) % 2**32)
                metric_rows.append({"seed": seed, "split": split, "method": method,
                                    "population": "common_foreground" if foreground_only else "full",
                                    "sources": len(y), "radius": entry["selection"]["radius"],
                                    "lambda": entry["selection"]["lambda"], **metrics,
                                    **{name + suffix: intervals[name][side] for name in METRICS
                                       for suffix, side in (("_lower", "lower"), ("_upper", "upper"))}})
                ids = [cache["sources"][index]["source_id"] for index in indices]
                populations.setdefault((split, method), []).append({"seed": seed, "ids": ids, "labels": y, "scores": scores})
                prediction_generators.append(prediction_rows(seed, split, method, cache, indices, y, prediction))
                source_generators.append(source_rows(seed, split, method, cache["sources"], indices, y, scores))
                for label in range(class_count):
                    group = scores[y == label]
                    class_rows.append({"seed": seed, "split": split, "method": method, "class_id": label,
                                       "class_name": classes[str(label)], "sources": len(group),
                                       **dict(zip(METRICS[:4], map(float, group.mean(0))))})
            directory = run.path / "results" / f"seed_{seed}" / split
            write_csv(directory / "predictions.csv", itertools.chain.from_iterable(prediction_generators), PREDICTION_FIELDS)
            write_csv(directory / "per_source.csv", itertools.chain.from_iterable(source_generators), SOURCE_FIELDS)
    _check_snapshot(run)
    aggregated, comparisons = _aggregate_populations(populations, class_count, settings)
    write_csv(run.path / "results/metrics.csv", metric_rows, list(metric_rows[0]))
    write_csv(run.path / "results/per_class.csv", class_rows, list(class_rows[0]))
    write_json(run.path / "results/paired_comparisons.json", comparisons)
    write_json(run.path / "results/aggregate_metrics.json", aggregated)
    summary = {**base, "complete": True, "phase": "complete", "training_performed": True,
               "test_evaluated": settings["mode"] == "full", "seeds": settings["seeds"],
               "image_size": settings["image_size"], "background_pairs": settings["background_pairs"],
               "selection_lock_sha256": lock_sha, "aggregate": aggregated, "paired_comparisons": comparisons,
               "covariance": covariance_reports,
               "optimization_iteration_limit_candidates": sum(int(row["iteration_limit_reached"]) for row in candidates),
               "uncertainty": "class-stratified source bootstrap of seed means; views/seeds are not independent sources",
               "caveats": ["ground-truth trimaps at train and test", "synthetic background interventions only",
                           "source CIs condition on the chosen training seeds; seed standard deviations are separate",
                           "zero/isotropic covariance cannot supply an informative rotation control"],
               "outputs": ["results/metrics.csv", "results/per_class.csv", "results/validation_grid.csv",
                           "results/paired_comparisons.json", "results/aggregate_metrics.json",
                           "results/seed_*/*/predictions.csv", "results/seed_*/*/per_source.csv",
                           "artifacts/selection_lock.json", "artifacts/eligibility_*.csv", "artifacts/covariance_*.npz"]}
    run.result(summary)
    return summary


def run_experiment(config, run, device, pilot=False):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("본 데이터 실험은 sbatch slurm_script/submit.sh로 제출하세요.")
    from .data import prepare_data
    from .environment import validate_environment
    from .model import load_frozen_model, prepare_model

    settings = experiment_settings(config, pilot)
    validate_environment(config)
    if config["data"]["image_validation"] != "all":
        raise ValueError("실험에는 image_validation=all이 필요합니다.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(settings["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run.result({"kind": "background_robustness_experiment", "complete": False, "phase": "data_integrity"})
    prepared = prepare_data(config, run, offline=True)
    run.result({"kind": "background_robustness_experiment", "complete": False, "phase": "model_integrity"})
    provenance = prepare_model(config, run, offline=True, record_result=False)
    sources, donors, classes = read_manifests(prepared["manifest_directory"])
    model = load_frozen_model(config, device)
    return execute_experiment(config, run, device, settings, sources, donors, classes,
                              prepared["manifest_fingerprint"], model, provenance["weights"]["sha256"])

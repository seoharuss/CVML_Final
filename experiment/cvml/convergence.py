"""Fixed-feature, train/validation-only checks of classifier iteration budgets."""
import copy
import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np

from .classifier import background_covariance
from .common import ROOT, digest_file, hash_json, resolve_path, write_json, write_npz
from .evaluation import METRICS, write_csv
from .experiment import METHODS, _check_snapshot, _dataset_artifacts, _fit_candidates
from .experiment_config import experiment_settings
from .features import FAMILIES, family_features
from .views import make_donor_plan, read_manifests

CRITICAL_CODE = ("classifier.py", "experiment.py", "experiment_config.py", "features.py",
                 "views.py", "model.py", "evaluation.py")
FIT_FIELDS = ("objective", "cross_entropy", "penalty", "gradient_max", "iterations",
              "evaluations", "iteration_limit_reached", "validation_score", *METRICS)


def _json(path):
    return json.loads(Path(path).read_text())


def candidate_key(row):
    return int(row["seed"]), row["method"], float(row["radius"]), float(row["lambda"])


def read_records(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("iteration_limit", "seed", "train_sources", "train_occurrences", "iterations", "evaluations"):
            if key in row:
                row[key] = int(row[key])
        for key in ("radius", "lambda", "seconds", *FIT_FIELDS):
            if key in row and key not in ("iterations", "evaluations", "iteration_limit_reached"):
                row[key] = float(row[key])
        for key in ("iteration_limit_reached", "reused"):
            if key in row:
                if row[key] not in ("True", "False"):
                    raise ValueError("Invalid reference boolean")
                row[key] = row[key] == "True"
    return rows


def prepare_reference(config, reference_id, iteration_limits):
    if Path(reference_id).name != reference_id or reference_id in (".", "..") or "\\" in reference_id:
        raise ValueError("reference-run에는 기존 실행 폴더 이름만 지정하세요.")
    runs = resolve_path(config["paths"]["runs"])
    reference = runs / reference_id
    if reference.is_symlink() or not reference.resolve().is_relative_to(runs):
        raise ValueError("Reference run must remain inside runs/")
    record = _json(reference / "run.json")
    summary = _json(reference / "results/summary.json")
    if record["stage"] != "run-experiment" or record["status"] != "completed" or not summary.get("complete"):
        raise ValueError("Reference must be a completed main experiment")
    if _json(reference / "config.json") != config:
        raise ValueError("분할·seed·탐색 범위·환경 등은 기존 실행 설정과 정확히 같아야 합니다.")
    settings = experiment_settings(config)
    limits = list(iteration_limits)
    if (not limits or any(type(value) is not int or value <= settings["head_max_iter"] for value in limits)
            or limits != sorted(set(limits))):
        raise ValueError("iteration-limits는 기존 상한보다 큰 정수를 오름차순으로 지정하세요.")
    lock = _json(reference / "artifacts/selection_lock.json")
    if lock["settings_sha256"] != hash_json(settings) or set(lock["seeds"]) != set(map(str, settings["seeds"])):
        raise ValueError("Reference settings/selection lock mismatch")
    code = _json(reference / "code_manifest.json")
    for name in CRITICAL_CODE:
        if digest_file(ROOT / "cvml" / name) != code.get("cvml/" + name):
            raise ValueError(f"기존 실험과 계산 코드가 달라졌습니다: {name}")
    sources, donors, classes = read_manifests(reference / "artifacts/manifests")
    manifest = _json(reference / "artifacts/manifests/manifest.json")
    if manifest["fingerprint"] != summary["manifest_fingerprint"]:
        raise ValueError("Reference manifest fingerprint mismatch")
    grid = read_records(reference / "results/validation_grid.csv")
    expected = len(settings["seeds"]) * (4 * len(settings["head_norms"]) + 2 * len(settings["lambdas"]))
    if len(grid) != expected or len({candidate_key(row) for row in grid}) != expected:
        raise ValueError("Reference validation grid is incomplete")
    files = ["run.json", "config.json", "code_manifest.json", "results/validation_grid.csv",
             "artifacts/selection_lock.json", "artifacts/manifests/manifest.json"]
    files += [f"artifacts/features_{seed}_{split}.json" for seed in settings["seeds"] for split in ("train", "val")]
    files += [f"artifacts/covariance_{seed}.npz" for seed in settings["seeds"]]
    return {"path": reference, "id": reference_id, "settings": settings, "limits": limits,
            "summary": summary, "lock": lock, "grid": grid, "sources": sources, "donors": donors,
            "classes": classes, "hashes": {name: digest_file(reference / name) for name in files}}


def prepare_history(config, reference, history_id):
    if Path(history_id).name != history_id or history_id in (".", "..") or "\\" in history_id:
        raise ValueError("history-run에는 완료된 수렴 점검 실행 폴더 이름만 지정하세요.")
    root = reference["path"].parent
    directory = root / history_id
    if directory.is_symlink() or not directory.resolve().is_relative_to(root):
        raise ValueError("History run must remain inside runs/")
    record, summary = _json(directory / "run.json"), _json(directory / "results/summary.json")
    if (record["stage"] != "check-convergence" or record["status"] != "completed"
            or not summary.get("complete") or summary.get("test_evaluated")
            or summary["reference_run"] != reference["id"] or _json(directory / "config.json") != config):
        raise ValueError("History must be a completed train/val diagnostic of the same reference/config")
    plan = _json(directory / "artifacts/convergence_plan.json")
    if plan["reference_files_sha256"] != reference["hashes"]:
        raise ValueError("History reference artifacts changed")
    code = _json(directory / "code_manifest.json")
    for name in CRITICAL_CODE:
        if digest_file(ROOT / "cvml" / name) != code.get("cvml/" + name):
            raise ValueError("History classifier/evaluation implementation differs")
    selected = read_records(directory / "results/selection_history.csv")
    fixed = read_records(directory / "results/fixed_reference_heads.csv")
    budgets = sorted({row["iteration_limit"] for row in selected})
    expected = {(seed, method) for seed in reference["settings"]["seeds"] for method in METHODS}
    for rows in (selected, fixed):
        for budget in budgets:
            subset = [row for row in rows if row["iteration_limit"] == budget]
            if len(subset) != len(expected) or {(row["seed"], row["method"]) for row in subset} != expected:
                raise ValueError("History has incomplete/duplicate selected head populations")
    if budgets[-1] >= reference["limits"][0]:
        raise ValueError("New budgets must be strictly larger than the history budget")
    files = ["run.json", "config.json", "code_manifest.json", "results/summary.json",
             "artifacts/convergence_plan.json", "results/fixed_reference_heads.csv", "results/selection_history.csv",
             "results/fixed_reference_deltas.csv", "results/selection_changes.csv", "results/candidate_deltas.csv"]
    files += [f"results/validation_grid_{budget}.csv" for budget in budgets]
    grid = read_records(directory / f"results/validation_grid_{budgets[-1]}.csv")
    if len(grid) != len(reference["grid"]) or len({candidate_key(row) for row in grid}) != len(grid):
        raise ValueError("History validation grid is incomplete")
    return {"path": directory, "id": history_id, "budgets": budgets, "last_budget": budgets[-1],
            "selected": selected, "fixed": fixed, "grid": grid, "summary": summary,
            "hashes": {name: digest_file(directory / name) for name in files}}


def load_recorded_features(config, reference, seed, split):
    if split not in ("train", "val"):
        raise ValueError("수렴 점검은 train/val 특징만 읽습니다. test는 사용할 수 없습니다.")
    return _load_recorded_cache(config, reference, seed, split)


def _load_recorded_cache(config, reference, seed, split):
    if split not in ("train", "val", "test"):
        raise ValueError("Unknown feature split")
    receipt = _json(reference["path"] / f"artifacts/features_{seed}_{split}.json")
    key = receipt["cache_key"]
    if len(key) != 64 or any(character not in "0123456789abcdef" for character in key):
        raise ValueError("Invalid reference feature cache key")
    directory = resolve_path(config["paths"]["cache"]) / "features" / key
    metadata_path, array_path = directory / "metadata.json", directory / "features.npy"
    if not metadata_path.is_file() or not array_path.is_file():
        raise FileNotFoundError(f"기존 특징 캐시가 없습니다. 재추출하지 않고 중단합니다: {directory}")
    metadata = _json(metadata_path)
    if metadata != receipt["metadata"] or metadata["key"] != key or hash_json(metadata["spec"]) != key:
        raise ValueError("Reference feature cache metadata changed")
    spec = metadata["spec"]
    sources, donors = reference["sources"][split], reference["donors"][split]
    settings = reference["settings"]
    plan = make_donor_plan(sources, donors, settings["background_pairs"], seed, split)
    if (spec["seed"] != seed or spec["split"] != split or spec["sources"] != hash_json(sources)
            or spec["donors"] != hash_json(donors) or spec["plan"] != hash_json(plan)
            or spec["manifest"] != reference["summary"]["manifest_fingerprint"]
            or spec["weights_sha256"] != reference["summary"]["weights_sha256"]):
        raise ValueError("Reference source/donor/split/weights changed")
    views = 1 + 2 * settings["background_pairs"]
    if not metadata["complete"] or metadata["completed_views"] != len(sources) * views:
        raise ValueError("Reference feature cache is incomplete")
    if digest_file(array_path) != metadata["features_sha256"]:
        raise ValueError("Reference feature cache checksum mismatch")
    features = np.load(array_path, mmap_mode="r", allow_pickle=False)
    if features.shape != (len(sources), views, len(FAMILIES), spec["dim"]) or features.dtype != np.float32:
        raise ValueError("Reference feature cache shape/dtype mismatch")
    for name in ("eligible", "patch_counts", "foreground_pixels"):
        if len(metadata[name]) != len(sources):
            raise ValueError("Reference feature eligibility length mismatch")
    eligible = np.asarray(metadata["eligible"], dtype=bool)
    labels = np.array([row["class_id"] for row in sources])
    if np.any(np.bincount(labels[eligible], minlength=len(reference["classes"])) == 0):
        raise ValueError("Every class needs eligible reference features")
    return {"features": features, "eligible": eligible, "patch_counts": np.asarray(metadata["patch_counts"]),
            "foreground_pixels": np.asarray(metadata["foreground_pixels"]), "sources": sources,
            "plan": plan, "key": key, "metadata": metadata, "path": str(directory), "reused": True}


def _row(record, budget):
    return {"iteration_limit": budget, **{key: record[key] for key in
            ("seed", "method", "radius", "lambda", *FIT_FIELDS)}}


def _comparison(new, old, budget, previous_budget):
    same = old is not None and candidate_key(new) == candidate_key(old)
    row = {"iteration_limit": budget, "previous_iteration_limit": previous_budget,
           "seed": new["seed"], "method": new["method"], "radius": new["radius"], "lambda": new["lambda"],
           "previous_radius": old["radius"] if old else "", "previous_lambda": old["lambda"] if old else "",
           "same_hyperparameters": same, "objective": new["objective"], "gradient_max": new["gradient_max"],
           "iteration_limit_reached": new["iteration_limit_reached"], "validation_score": new["validation_score"],
           "objective_delta": new["objective"] - old["objective"] if same else "",
           "objective_relative_change": ((new["objective"] - old["objective"]) / max(abs(old["objective"]), 1e-12)) if same else "",
           "gradient_delta": new["gradient_max"] - old["gradient_max"] if same else "",
           "validation_score_delta": new["validation_score"] - old["validation_score"] if old else "",
           "original_macro_accuracy_delta": new["original_macro_accuracy"] - old["original_macro_accuracy"] if old else "",
           "background_macro_accuracy_delta": new["background_macro_accuracy"] - old["background_macro_accuracy"] if old else ""}
    return row


def _write_rows(path, rows):
    if rows:
        write_csv(path, rows, list(rows[0]))


def execute_convergence(config, run, device, reference, history=None, finalization_policy=None):
    _check_snapshot(run)
    if finalization_policy is not None:
        from .finalization import validate_policy
        finalization_policy = validate_policy(finalization_policy)
    settings, seeds = reference["settings"], reference["settings"]["seeds"]
    baseline_budget = settings["head_max_iter"]
    baseline_selected = {(seed, method): reference["lock"]["seeds"][str(seed)][method]
                         for seed in seeds for method in METHODS}
    baseline_grid = {candidate_key(row): row for row in reference["grid"]}
    plan = {"reference_run": reference["id"], "baseline_iteration_limit": baseline_budget,
            "iteration_limits": reference["limits"], "test_evaluated": False,
            "restart": "fresh identical initial parameters per candidate and iteration budget; no warm start",
            "fixed_reference_heads": "retrain every reference setting as well as repeat the original selection rule",
            "gradient_definition": "maximum absolute gradient of centered-direction and bias parameters at best training objective",
            "gradient_tolerance": 1e-7, "cache_policy": "read-only recorded train/val features; missing/corrupt cache fails",
            "reference_files_sha256": reference["hashes"],
            "history_run": history["id"] if history else None,
            "history_files_sha256": history["hashes"] if history else {},
            "finalization_policy": finalization_policy,
            "test_policy": "read cached test features only after all heads and the final budget are locked"}
    if finalization_policy is not None and len(reference["limits"]) < 2:
        raise ValueError("Finalization needs two new budgets for a stability comparison")
    write_json(run.path / "artifacts/convergence_plan.json", plan)
    shutil.copytree(reference["path"] / "artifacts/manifests", run.path / "artifacts/manifests")
    shutil.copy2(reference["path"] / "artifacts/selection_lock.json", run.path / "artifacts/reference_selection_lock.json")
    shutil.copy2(reference["path"] / "results/validation_grid.csv", run.path / f"results/validation_grid_{baseline_budget}.csv")
    caches, matrices, references = {}, {}, {}
    for seed in seeds:
        caches[seed] = {}
        for split in ("train", "val"):
            cache = load_recorded_features(config, reference, seed, split)
            caches[seed][split] = cache
            _dataset_artifacts(run, seed, split, cache, references)
            run.event("feature_cache_reused", seed=seed, split=split, cache_key=cache["key"], read_only=True)
        with np.load(reference["path"] / f"artifacts/covariance_{seed}.npz", allow_pickle=False) as saved:
            matrices[seed] = {"fg_covariance": saved["C_bg"].copy(), "fg_rotated": saved["C_rotated"].copy()}
            q = saved["Q"].copy()
        foreground, _, _ = family_features(caches[seed]["train"], "foreground", True)
        covariance = matrices[seed]["fg_covariance"]
        if not np.allclose(background_covariance(foreground), covariance, rtol=1e-10, atol=1e-11):
            raise ValueError("Reference covariance does not match the recorded train features")
        if (not np.allclose(q.T @ q, np.eye(len(q)), atol=1e-10)
                or not np.allclose(q @ covariance @ q.T, matrices[seed]["fg_rotated"], rtol=1e-10, atol=1e-11)):
            raise ValueError("Reference rotation control changed")
        shutil.copy2(reference["path"] / f"artifacts/covariance_{seed}.npz", run.path / f"artifacts/covariance_{seed}.npz")
    fixed_history = [_row(row, baseline_budget) for row in baseline_selected.values()]
    selected_history = copy.deepcopy(fixed_history)
    fixed_deltas, candidate_deltas, selection_changes, budget_summaries = [], [], [], {}
    previous_fixed, previous_selected, previous_grid = baseline_selected, baseline_selected, baseline_grid
    previous_budget = baseline_budget
    if history:
        fixed_history, selected_history = copy.deepcopy(history["fixed"]), copy.deepcopy(history["selected"])
        previous_budget = history["last_budget"]
        previous_fixed = {(row["seed"], row["method"]): row for row in fixed_history if row["iteration_limit"] == previous_budget}
        previous_selected = {(row["seed"], row["method"]): row for row in selected_history if row["iteration_limit"] == previous_budget}
        previous_grid = {candidate_key(row): row for row in history["grid"]}
        budget_summaries.update(history["summary"]["budgets"])
        for name, destination in (("fixed_reference_deltas.csv", fixed_deltas),
                                  ("selection_changes.csv", selection_changes), ("candidate_deltas.csv", candidate_deltas)):
            destination.extend(read_records(history["path"] / "results" / name))
        for budget in history["budgets"]:
            shutil.copy2(history["path"] / f"results/validation_grid_{budget}.csv", run.path / f"results/validation_grid_{budget}.csv")
    new_selected, stationarity = {}, []
    cache_root = resolve_path(config["paths"]["cache"]) / "classifiers"
    for budget in reference["limits"]:
        _check_snapshot(run)
        for name, expected in reference["hashes"].items():
            if digest_file(reference["path"] / name) != expected:
                raise ValueError("Reference artifacts changed during convergence check")
        if history:
            for name, expected in history["hashes"].items():
                if digest_file(history["path"] / name) != expected:
                    raise ValueError("History artifacts changed during convergence check")
        budget_settings = {**settings, "head_max_iter": budget}
        write_json(run.path / f"artifacts/resolved_experiment_{budget}.json", budget_settings)
        records, fixed, selected = [], {}, {}
        for seed in seeds:
            run.result({"kind": "classifier_convergence", "complete": False, "reference_run": reference["id"],
                        "phase": "train_validation", "iteration_limit": budget, "seed": seed, "test_evaluated": False})
            print(f"convergence budget={budget} seed={seed}", flush=True)
            train, val = caches[seed]["train"], caches[seed]["val"]
            chosen = {}
            for method in ("cls_original", "global_original", "fg_original", "fg_augmentation"):
                chosen[method] = _fit_candidates(method, train, val, None, settings["head_norms"], [0.0], seed,
                    len(reference["classes"]), budget_settings, device, cache_root, records)
            radius = chosen["fg_augmentation"]["selection"]["radius"]
            for method, matrix in matrices[seed].items():
                chosen[method] = _fit_candidates(method, train, val, matrix, [radius], settings["lambdas"], seed,
                    len(reference["classes"]), budget_settings, device, cache_root, records)
            for method, entry in chosen.items():
                key = (seed, method)
                selected[key] = entry["selection"]
                path = run.path / "results" / f"budget_{budget}/seed_{seed}/heads/{method}.npz"
                write_npz(path, weight=entry["head"]["weight"], bias=entry["head"]["bias"])
                if finalization_policy is not None:
                    from .finalization import projected_stationarity
                    family, foreground_only, original_only = METHODS[method]
                    x, y, _ = family_features(train, family, foreground_only, original_only)
                    diagnostic = projected_stationarity(entry["head"], x, y, matrices[seed].get(method),
                        entry["selection"]["radius"], entry["selection"]["lambda"], device)
                    if not np.isclose(diagnostic["objective"], entry["selection"]["objective"], rtol=1e-8, atol=1e-10):
                        raise ValueError("Independent stationarity objective differs from the fitted objective")
                    stationarity.append({"iteration_limit": budget, "seed": seed, "method": method,
                                         "raw_parameter_gradient_max": entry["selection"]["gradient_max"], **diagnostic})
                old = baseline_selected[key]
                if candidate_key(old) == candidate_key(entry["selection"]):
                    fixed[key] = entry["selection"]
                else:
                    extra = _fit_candidates(method, train, val, matrices[seed].get(method), [old["radius"]],
                        [old["lambda"]], seed, len(reference["classes"]), budget_settings, device, cache_root, [])
                    fixed[key] = extra["selection"]
                    write_npz(path.parent.parent / "fixed_reference_heads" / f"{method}.npz",
                              weight=extra["head"]["weight"], bias=extra["head"]["bias"])
                fixed_history.append(_row(fixed[key], budget))
                selected_history.append(_row(selected[key], budget))
                fixed_deltas.append(_comparison(fixed[key], previous_fixed[key], budget, previous_budget))
                selection_changes.append(_comparison(selected[key], previous_selected[key], budget, previous_budget))
            _write_rows(run.path / f"results/validation_grid_{budget}.csv", records)
            _write_rows(run.path / "results/fixed_reference_heads.csv", fixed_history)
            _write_rows(run.path / "results/selection_history.csv", selected_history)
            _write_rows(run.path / "results/fixed_reference_deltas.csv", fixed_deltas)
            _write_rows(run.path / "results/selection_changes.csv", selection_changes)
            _write_rows(run.path / "results/projected_gradients.csv", stationarity)
        for row in records:
            candidate_deltas.append(_comparison(row, previous_grid.get(candidate_key(row)), budget, previous_budget))
        _write_rows(run.path / "results/candidate_deltas.csv", candidate_deltas)
        budget_summaries[str(budget)] = {"grid_candidates": len(records),
            "grid_iteration_limit_hits": sum(row["iteration_limit_reached"] for row in records),
            "selected_iteration_limit_hits": sum(row["iteration_limit_reached"] for row in selected.values()),
            "selected_gradients_above_tolerance": sum(row["gradient_max"] > 1e-7 for row in selected.values()),
            "selection_changes_from_previous_budget": sum(candidate_key(row) != candidate_key(previous_selected[key])
                                                          for key, row in selected.items())}
        previous_fixed, previous_selected = fixed, selected
        previous_grid = {candidate_key(row): row for row in records}
        previous_budget = budget
        new_selected[budget] = copy.deepcopy(selected)
    _check_snapshot(run)
    for name, expected in reference["hashes"].items():
        if digest_file(reference["path"] / name) != expected:
            raise ValueError("Reference artifacts changed during convergence check")
    if history:
        for name, expected in history["hashes"].items():
            if digest_file(history["path"] / name) != expected:
                raise ValueError("History artifacts changed during convergence check")
    summary = {"kind": "classifier_convergence", "complete": True, "phase": "complete",
               "reference_run": reference["id"], "manifest_fingerprint": reference["summary"]["manifest_fingerprint"],
               "weights_sha256": reference["summary"]["weights_sha256"], "baseline_iteration_limit": baseline_budget,
               "iteration_limits": reference["limits"], "history_run": history["id"] if history else None,
               "seeds": seeds, "feature_caches_reused": 2 * len(seeds),
               "features_extracted": False, "backbone_loaded": False, "test_evaluated": False,
               "splits_used": ["train", "val"],
               "budgets": budget_summaries,
               "interpretation": "Compare matched-configuration objective/gradient/validation changes; reaching a budget or stable validation alone does not certify convergence.",
               "outputs": ["results/validation_grid_*.csv", "results/fixed_reference_heads.csv",
                           "results/fixed_reference_deltas.csv", "results/selection_history.csv",
                           "results/selection_changes.csv", "results/candidate_deltas.csv", "results/budget_*/seed_*/heads/*.npz"]}
    if finalization_policy is not None:
        from .finalization import finish_finalization
        summary["outputs"] += ["results/projected_gradients.csv", "results/finalization_checks.csv",
                               "artifacts/finalization_decision.json"]
        run.result({**summary, "complete": False, "phase": "finalization_decision", "diagnostics_complete": True})
        summary = finish_finalization(config, run, device, reference, new_selected, stationarity,
                                      finalization_policy, summary)
    else:
        run.result(summary)
    return summary


def run_convergence(config, run, device, reference_id, iteration_limits, history_id=None, finalization_policy=None):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("수렴 점검은 sbatch slurm_script/submit_convergence.sh로 제출하세요.")
    from .environment import validate_environment
    validate_environment(config)
    reference = prepare_reference(config, reference_id, iteration_limits)
    history = prepare_history(config, reference, history_id) if history_id else None
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(reference["settings"]["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = _json(reference["path"] / f"artifacts/features_{reference['settings']['seeds'][0]}_train.json")["metadata"]["spec"]
    if original["torch_version"] != torch.__version__:
        raise ValueError("Reference and convergence PyTorch versions differ")
    if device.startswith("cuda") and original["device"] != torch.cuda.get_device_name(device):
        raise ValueError("Reference and convergence GPU models differ")
    return execute_convergence(config, run, device, reference, history, finalization_policy)

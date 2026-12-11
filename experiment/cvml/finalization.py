"""Train/val stability decision, immutable head lock, then cached-test evaluation."""
import itertools
import math
from pathlib import Path

import numpy as np

from .classifier import _check_head, predict_head
from .common import digest_file, hash_json, write_json
from .evaluation import (METRICS, PREDICTION_FIELDS, SOURCE_FIELDS, bootstrap_scores,
                         metrics_from_scores, prediction_rows, source_rows, source_scores, write_csv)
from .experiment import METHODS, _aggregate_populations, _check_snapshot, _dataset_artifacts
from .features import family_features

DEFAULT_POLICY = {"objective_rtol": 0.001, "objective_atol": 1e-7,
                  "validation_atol": 0.001, "projected_gradient_tol": 1e-5}


def validate_policy(policy):
    if set(policy) != set(DEFAULT_POLICY):
        raise ValueError("Unknown/missing finalization thresholds")
    if any(not math.isfinite(value) or value < 0 for value in policy.values()) or policy["projected_gradient_tol"] <= 0:
        raise ValueError("Finalization thresholds must be finite and nonnegative; gradient tolerance must be positive")
    return dict(policy)


def projected_stationarity(head, features, labels, covariance, radius, regularization, device):
    """Gradient tangent to class-centered, fixed-Frobenius-norm W and centered b.

    Unlike the free direction parameter's gradient, this does not shrink merely
    because that redundant direction parameter grows in length.
    """
    import torch
    import torch.nn.functional as functional

    n, views, dimension = features.shape
    _check_head(head["weight"], head["bias"], len(head["bias"]), dimension, radius)
    x = torch.as_tensor(np.ascontiguousarray(features.reshape(-1, dimension)), dtype=torch.float64, device=device)
    y = torch.as_tensor(np.repeat(labels, views), dtype=torch.long, device=device)
    weight = torch.tensor(head["weight"], dtype=torch.float64, device=device, requires_grad=True)
    bias = torch.tensor(head["bias"], dtype=torch.float64, device=device, requires_grad=True)
    loss = functional.cross_entropy(x @ weight.T + bias, y)
    if regularization:
        matrix = torch.as_tensor(covariance, dtype=torch.float64, device=device)
        loss = loss + regularization * ((weight @ matrix) * weight).sum().clamp_min(0) / radius**2
    grad_w, grad_b = torch.autograd.grad(loss, (weight, bias))
    centered = grad_w - grad_w.mean(0, keepdim=True)
    tangent = centered - weight * (centered * weight).sum() / radius**2
    grad_b = grad_b - grad_b.mean()
    if not all(torch.isfinite(value).all().item() for value in (loss, tangent, grad_b)):
        raise ValueError("Non-finite projected stationarity diagnostic")
    return {"objective": loss.item(),
            "projected_gradient_max": max(tangent.abs().max().item(), grad_b.abs().max().item()),
            "projected_weight_gradient_max": tangent.abs().max().item(),
            "centered_bias_gradient_max": grad_b.abs().max().item(),
            "projected_gradient_l2": torch.sqrt(tangent.square().sum() + grad_b.square().sum()).item(),
            "sources": n, "occurrences": n * views}


def stability_decision(previous, current, diagnostics, previous_budget, current_budget, policy):
    policy = validate_policy(policy)
    if set(previous) != set(current) or not current:
        raise ValueError("Stability comparison requires identical nonempty seed/method populations")
    lookup = {}
    for row in diagnostics:
        key = (row["iteration_limit"], row["seed"], row["method"])
        if key in lookup:
            raise ValueError("Duplicate stationarity record")
        lookup[key] = row
    checks = []
    for key, new in current.items():
        old = previous[key]
        diagnostic = lookup[(current_budget, *key)]
        old_diagnostic = lookup[(previous_budget, *key)]
        numeric = [new["objective"], old["objective"], new["validation_score"], old["validation_score"],
                   new["gradient_max"], old["gradient_max"],
                   diagnostic["projected_gradient_max"], old_diagnostic["projected_gradient_max"]]
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Non-finite stability comparison")
        same = new["radius"] == old["radius"] and new["lambda"] == old["lambda"]
        objective_delta = new["objective"] - old["objective"] if same else None
        validation_delta = new["validation_score"] - old["validation_score"]
        objective_stable = same and abs(objective_delta) <= policy["objective_atol"] + policy["objective_rtol"] * abs(old["objective"])
        validation_stable = abs(validation_delta) <= policy["validation_atol"]
        stationary = diagnostic["projected_gradient_max"] <= policy["projected_gradient_tol"]
        reasons = []
        for ok, reason in ((same, "selected_settings_changed"), (objective_stable, "objective_not_stable"),
                           (validation_stable, "validation_not_stable"), (stationary, "projected_gradient_above_tolerance")):
            if not ok:
                reasons.append(reason)
        checks.append({"seed": key[0], "method": key[1], "previous_budget": previous_budget,
                       "final_budget": current_budget, "previous_radius": old["radius"], "radius": new["radius"],
                       "previous_lambda": old["lambda"], "lambda": new["lambda"],
                       "same_settings": same, "objective_delta": objective_delta,
                       "validation_score_delta": validation_delta,
                       "raw_parameter_gradient_max": new["gradient_max"],
                       "previous_projected_gradient_max": old_diagnostic["projected_gradient_max"],
                       "projected_gradient_max": diagnostic["projected_gradient_max"],
                       "iterations": new["iterations"], "evaluations": new["evaluations"],
                       "nominal_evaluation_limit": current_budget * 5 // 4,
                       "evaluation_budget_reached": new["evaluations"] >= current_budget * 5 // 4,
                       "raw_gradient_tolerance_met": new["gradient_max"] <= 1e-7,
                       "iteration_limit_reached": new["iteration_limit_reached"],
                       "eligible": not reasons, "reasons": ";".join(reasons)})
    return {"eligible": all(row["eligible"] for row in checks), "policy": policy,
            "previous_budget": previous_budget, "final_budget": current_budget,
            "train_val_only": True, "test_metrics_used": False, "checks": checks,
            "interpretation": "Practical stationarity and budget stability under fixed tolerances; not a certificate of global optimality."}


def _safe_head_path(run, relative):
    relative = Path(relative)
    path = run.path / relative
    if relative.is_absolute() or ".." in relative.parts or path.is_symlink() or not path.resolve().is_relative_to(run.path.resolve()):
        raise ValueError("Selected head must remain inside the current run")
    return path


def validate_final_lock(run, reference, lock_sha):
    from .convergence import _json
    lock_path = run.path / "artifacts/final_selection_lock.json"
    if digest_file(lock_path) != lock_sha:
        raise ValueError("Final selection lock changed")
    lock = _json(lock_path)
    decision_path = run.path / "artifacts/finalization_decision.json"
    decision = _json(decision_path)
    if digest_file(decision_path) != lock["decision_sha256"]:
        raise ValueError("Final stability decision changed")
    if not decision["eligible"]:
        authorization = lock.get("authorization", {})
        acceptance_path = run.path / "artifacts/convergence_acceptance.json"
        if (run.record["stage"] != "evaluate-frozen"
                or authorization.get("mode") != "user_accepted_unresolved_convergence"
                or not acceptance_path.is_file()
                or digest_file(acceptance_path) != authorization.get("acceptance_sha256")):
            raise ValueError("Final stability decision did not pass and has no explicit acceptance")
        acceptance = _json(acceptance_path)
        expected_heads = {seed: {method: entry["selected_head_sha256"] for method, entry in methods.items()}
                          for seed, methods in lock["seeds"].items()}
        if (acceptance.get("accepted_unresolved_convergence") is not True
                or acceptance.get("evaluation_only") is not True
                or acceptance.get("training_permitted") is not False
                or acceptance.get("head_budget") != lock["final_iteration_limit"]
                or acceptance.get("source_decision_sha256") != lock["decision_sha256"]
                or acceptance.get("head_source_run") != lock.get("head_source_run")
                or acceptance.get("selected_head_sha256") != expected_heads):
            raise ValueError("Explicit convergence acceptance does not match the locked heads/decision")
    if (decision["final_budget"] != lock["final_iteration_limit"]
            or lock["final_iteration_limit"] != reference["limits"][-1]
            or hash_json(_json(run.path / "config.json")) != lock["config_sha256"]):
        raise ValueError("Final budget/config differs from the locked decision")
    if lock["manifest_fingerprint"] != reference["summary"]["manifest_fingerprint"]:
        raise ValueError("Final lock manifest changed")
    if set(lock["seeds"]) != set(map(str, reference["settings"]["seeds"])):
        raise ValueError("Not all seeds were locked before test")
    classes = len(reference["classes"])
    for seed, methods in lock["seeds"].items():
        if set(methods) != set(METHODS):
            raise ValueError("Not all methods were locked before test")
        dimension = _json(reference["path"] / f"artifacts/features_{seed}_train.json")["metadata"]["spec"]["dim"]
        for entry in methods.values():
            path = _safe_head_path(run, entry["selected_head"])
            if digest_file(path) != entry["selected_head_sha256"]:
                raise ValueError("Selected final head changed")
            with np.load(path, allow_pickle=False) as values:
                _check_head(values["weight"], values["bias"], classes, dimension, entry["radius"])
    return lock


def load_locked_test_cache(config, run, reference, seed, lock_sha):
    from .convergence import _load_recorded_cache
    if seed not in reference["settings"]["seeds"]:
        raise ValueError("Test seed was not prespecified")
    validate_final_lock(run, reference, lock_sha)
    return _load_recorded_cache(config, reference, seed, "test")


def evaluate_locked_heads(config, run, device, reference, lock_sha, qualitative_writer=None):
    settings, classes = reference["settings"], reference["classes"]
    output = run.path / "results/final_test"
    populations, rows, class_rows, references = {}, [], [], {}
    for seed in settings["seeds"]:
        _check_snapshot(run)
        lock = validate_final_lock(run, reference, lock_sha)
        run.event("final_test_phase_started", seed=seed, final_budget=lock["final_iteration_limit"], lock_sha256=lock_sha)
        cache = load_locked_test_cache(config, run, reference, seed, lock_sha)
        _dataset_artifacts(run, seed, "test", cache, references)
        run.event("feature_cache_reused", seed=seed, split="test", cache_key=cache["key"], read_only=True, after_final_lock=True)
        predictions, sources, by_method = [], [], {}
        for method, (family, foreground_only, _) in METHODS.items():
            entry = lock["seeds"][str(seed)][method]
            path = _safe_head_path(run, entry["selected_head"])
            if digest_file(path) != entry["selected_head_sha256"]:
                raise ValueError("Selected head changed during final evaluation")
            with np.load(path, allow_pickle=False) as values:
                head = {key: values[key].copy() for key in ("weight", "bias")}
            x, y, indices = family_features(cache, family, foreground_only)
            prediction = predict_head(head, x, y, device)
            if qualitative_writer is not None:
                by_method[method] = {"indices": indices, "labels": y, "prediction": prediction}
            scores = source_scores(prediction)
            metrics = metrics_from_scores(scores, y, len(classes))
            intervals = bootstrap_scores(scores, y, len(classes), settings["bootstrap_samples"],
                                         settings["bootstrap_confidence"], (seed + 1729) % 2**32)
            rows.append({"seed": seed, "split": "test", "method": method, "result_role": "final_test",
                         "head_max_iter": lock["final_iteration_limit"],
                         "head_source_run": lock.get("head_source_run", run.id),
                         "convergence_status": "unresolved_user_accepted" if lock.get("authorization") else "stability_policy_passed",
                         "population": "common_foreground" if foreground_only else "full", "sources": len(y),
                         "radius": entry["radius"], "lambda": entry["lambda"], **metrics,
                         **{name + suffix: intervals[name][side] for name in METRICS
                            for suffix, side in (("_lower", "lower"), ("_upper", "upper"))}})
            ids = [cache["sources"][index]["source_id"] for index in indices]
            populations.setdefault(("test", method), []).append({"seed": seed, "ids": ids, "labels": y, "scores": scores})
            predictions.append(prediction_rows(seed, "test", method, cache, indices, y, prediction))
            sources.append(source_rows(seed, "test", method, cache["sources"], indices, y, scores))
            for label in range(len(classes)):
                group = scores[y == label]
                class_rows.append({"seed": seed, "split": "test", "method": method, "class_id": label,
                                   "class_name": classes[str(label)], "sources": len(group),
                                   **dict(zip(METRICS[:4], map(float, group.mean(0))))})
        directory = output / f"seed_{seed}/test"
        write_csv(directory / "predictions.csv", itertools.chain.from_iterable(predictions), PREDICTION_FIELDS)
        write_csv(directory / "per_source.csv", itertools.chain.from_iterable(sources), SOURCE_FIELDS)
        if qualitative_writer is not None:
            qualitative_writer.collect(seed, cache, by_method, lock)
    _check_snapshot(run)
    validate_final_lock(run, reference, lock_sha)
    aggregate, paired = _aggregate_populations(populations, len(classes), settings)
    write_csv(output / "metrics.csv", rows, list(rows[0]))
    write_csv(output / "per_class.csv", class_rows, list(class_rows[0]))
    write_json(output / "aggregate_metrics.json", aggregate)
    write_json(output / "paired_comparisons.json", paired)
    result = {"kind": "final_test_evaluation", "complete": True, "result_role": "final_test",
              "final_iteration_limit": lock["final_iteration_limit"], "selection_lock_sha256": lock_sha,
              "reference_250_run": reference["id"], "seeds": settings["seeds"],
              "test_evaluated": True, "test_features_reused": True, "aggregate": aggregate, "paired_comparisons": paired,
              "head_source_run": lock.get("head_source_run", run.id),
              "convergence_status": "unresolved_user_accepted" if lock.get("authorization") else "stability_policy_passed",
              "authorization_mode": lock.get("authorization", {}).get("mode", "stability_policy_passed"),
              "caveats": ["ground-truth trimaps at train and test", "synthetic backgrounds",
                          "source confidence intervals condition on the fixed training seeds",
                          "the earlier +0.160 percentage-point result belongs to the 250-iteration reference"]}
    if lock.get("authorization"):
        result["caveats"].append("Unresolved convergence was explicitly accepted; this evaluation does not certify convergence.")
    if qualitative_writer is not None:
        result["qualitative"] = qualitative_writer.finalize()
    write_json(output / "summary.json", result)
    return result


def finish_finalization(config, run, device, reference, selected_by_budget, diagnostics, policy, summary):
    budgets = sorted(selected_by_budget)
    if len(budgets) < 2:
        raise ValueError("Finalization requires two new budgets")
    previous_budget, final_budget = budgets[-2:]
    expected = {(seed, method) for seed in reference["settings"]["seeds"] for method in METHODS}
    if any(set(selected_by_budget[budget]) != expected for budget in (previous_budget, final_budget)):
        raise ValueError("Incomplete final seed/method population")
    decision = stability_decision(selected_by_budget[previous_budget], selected_by_budget[final_budget],
                                  diagnostics, previous_budget, final_budget, policy)
    decision_path = run.path / "artifacts/finalization_decision.json"
    write_json(decision_path, decision)
    write_csv(run.path / "results/finalization_checks.csv", decision["checks"], list(decision["checks"][0]))
    if not decision["eligible"]:
        review = {"status": "review_required", "automatic_budget_extensions": False,
                  "failed_heads": [row for row in decision["checks"] if not row["eligible"]],
                  "parameterization": "W = r * centered(A) / norm(centered(A)); scale of A is redundant",
                  "gradient_review": "Compare recorded free-parameter gradients with projected W/b gradients; small raw gradients alone do not establish stationarity.",
                  "termination_review": {"optimizer": "FP64 LBFGS strong_wolfe", "tolerance_grad": 1e-7,
                                         "tolerance_change": 1e-10,
                                         "default_max_eval": "max_iter * 5 // 4",
                                         "note": "Iteration cap, evaluation budget, gradient and change criteria can terminate fitting; the old fitter does not record an exact stop reason. Inspect evaluations and both gradient diagnostics before changing the solver."}}
        write_json(run.path / "results/parameterization_termination_review.json", review)
        summary = {**summary, "phase": "review_required", "finalization_status": "blocked_unstable",
                   "final_evaluation_complete": False, "test_evaluated": False,
                   "stability_decision": {key: value for key, value in decision.items() if key != "checks"},
                   "needs_optimizer_review": True,
                   "outputs": [*summary["outputs"], "results/parameterization_termination_review.json"]}
        run.result(summary)
        return summary
    lock = {"version": 1, "final_iteration_limit": final_budget, "reference_250_run": reference["id"],
            "history_run": summary.get("history_run"), "manifest_fingerprint": reference["summary"]["manifest_fingerprint"],
            "config_sha256": hash_json(config), "decision_sha256": digest_file(decision_path),
            "selection_inputs": ["train", "val"], "new_test_inference_before_lock": False,
            "stability_policy": dict(policy), "seeds": {}}
    for seed in reference["settings"]["seeds"]:
        lock["seeds"][str(seed)] = {}
        for method in METHODS:
            row = selected_by_budget[final_budget][(seed, method)]
            relative = f"results/budget_{final_budget}/seed_{seed}/heads/{method}.npz"
            lock["seeds"][str(seed)][method] = {"radius": row["radius"], "lambda": row["lambda"],
                "validation_score": row["validation_score"], "selected_head": relative,
                "selected_head_sha256": digest_file(_safe_head_path(run, relative))}
    lock_path = run.path / "artifacts/final_selection_lock.json"
    write_json(lock_path, lock)
    lock_sha = digest_file(lock_path)
    validate_final_lock(run, reference, lock_sha)
    run.event("final_heads_locked", sha256=lock_sha, final_budget=final_budget, head_count=len(expected), test_seen=False)
    run.result({**summary, "complete": False, "phase": "final_test", "finalization_status": "locked",
                "final_iteration_limit": final_budget})
    final = evaluate_locked_heads(config, run, device, reference, lock_sha)
    summary = {**summary, "phase": "complete", "finalization_status": "evaluated", "test_evaluated": True,
               "final_evaluation_complete": True, "final_iteration_limit": final_budget,
               "feature_caches_reused": 3 * len(reference["settings"]["seeds"]),
               "splits_used": ["train", "val", "test"], "final_test_results": final,
               "final_test_directory": "results/final_test", "final_selection_lock_sha256": lock_sha,
               "outputs": [*summary["outputs"], "artifacts/final_selection_lock.json",
                           "results/final_test/summary.json", "results/final_test/metrics.csv",
                           "results/final_test/aggregate_metrics.json", "results/final_test/paired_comparisons.json",
                           "results/final_test/seed_*/test/predictions.csv", "results/final_test/seed_*/test/per_source.csv"]}
    run.result(summary)
    return summary

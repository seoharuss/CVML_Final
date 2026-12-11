"""Evaluate existing selected heads with explicit acceptance of unresolved convergence."""
import os
import shutil
from pathlib import Path

import numpy as np

from .classifier import _check_head
from .common import ROOT, digest_file, hash_json, resolve_path, write_json
from .convergence import CRITICAL_CODE, _json, prepare_reference, read_records
from .experiment import METHODS, _check_snapshot
from .finalization import evaluate_locked_heads, validate_final_lock


def prepare_frozen_source(config, source_id, budget, accept_unresolved=False):
    if Path(source_id).name != source_id or source_id in (".", "..") or "\\" in source_id:
        raise ValueError("source-run에는 기존 실행 폴더 이름만 지정하세요.")
    runs = resolve_path(config["paths"]["runs"])
    directory = runs / source_id
    if directory.is_symlink() or not directory.resolve().is_relative_to(runs):
        raise ValueError("Head source must remain inside runs/")
    record, summary = _json(directory / "run.json"), _json(directory / "results/summary.json")
    if record["stage"] != "check-convergence" or record["status"] != "completed" or not summary.get("complete"):
        raise ValueError("Head source must be a completed convergence diagnostic")
    if _json(directory / "config.json") != config:
        raise ValueError("저장된 head와 데이터·환경·실험 설정이 정확히 같아야 합니다.")
    decision = _json(directory / "artifacts/finalization_decision.json")
    if type(budget) is not int or budget != decision["final_budget"]:
        raise ValueError("head-budget은 저장된 최종 진단 예산과 같아야 합니다.")
    if not decision["eligible"] and not accept_unresolved:
        raise PermissionError("수렴 미확인 head 평가에는 --accept-unresolved-convergence가 필요합니다.")
    reference = prepare_reference(config, summary["reference_run"], [budget])
    if _json(directory / "artifacts/convergence_plan.json")["reference_files_sha256"] != reference["hashes"]:
        raise ValueError("Reference artifacts differ from the saved diagnostic")
    code = _json(directory / "code_manifest.json")
    for name in CRITICAL_CODE:
        if digest_file(ROOT / "cvml" / name) != code.get("cvml/" + name):
            raise ValueError("Head training/feature/metric code changed: " + name)
    selected = [row for row in read_records(directory / "results/selection_history.csv")
                if row["iteration_limit"] == budget]
    expected = {(seed, method) for seed in reference["settings"]["seeds"] for method in METHODS}
    if len(selected) != len(expected) or {(row["seed"], row["method"]) for row in selected} != expected:
        raise ValueError("Saved selected heads are incomplete or duplicated")
    heads = {}
    files = ["run.json", "config.json", "code_manifest.json", "results/summary.json",
             "artifacts/convergence_plan.json", "artifacts/finalization_decision.json",
             "results/selection_history.csv", "results/projected_gradients.csv", "results/finalization_checks.csv"]
    review = "results/parameterization_termination_review.json"
    if (directory / review).is_file():
        files.append(review)
    for row in selected:
        relative = f"results/budget_{budget}/seed_{row['seed']}/heads/{row['method']}.npz"
        path = directory / relative
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Saved head escapes its source run")
        dimension = _json(reference["path"] / f"artifacts/features_{row['seed']}_train.json")["metadata"]["spec"]["dim"]
        with np.load(path, allow_pickle=False) as values:
            _check_head(values["weight"], values["bias"], len(reference["classes"]), dimension, row["radius"])
        files.append(relative)
        heads[(row["seed"], row["method"])] = {"selection": row, "relative": relative, "sha256": digest_file(path)}
    return {"id": source_id, "path": directory, "budget": budget, "decision": decision,
            "accepted_unresolved": not decision["eligible"] and bool(accept_unresolved), "reference": reference,
            "heads": heads, "hashes": {name: digest_file(directory / name) for name in files}}


def _verify_source(source):
    for name, expected in source["hashes"].items():
        if digest_file(source["path"] / name) != expected:
            raise ValueError("Saved head or convergence diagnostics changed: " + name)
    for name, expected in source["reference"]["hashes"].items():
        if digest_file(source["reference"]["path"] / name) != expected:
            raise ValueError("Original feature/split provenance changed: " + name)


def execute_frozen_evaluation(config, run, device, source, qualitative_per_class=1, qualitative_disagreements=3):
    _check_snapshot(run)
    _verify_source(source)
    if any(type(value) is not int or not 0 <= value <= 10 for value in (qualitative_per_class, qualitative_disagreements)):
        raise ValueError("정성 표본 수는 각각 0~10 정수여야 합니다.")
    reference, budget = source["reference"], source["budget"]
    mode = "user_accepted_unresolved_convergence" if source["accepted_unresolved"] else "stability_policy_passed"
    base = {"kind": "fixed_head_test_evaluation", "head_source_run": source["id"],
            "reference_250_run": reference["id"], "final_iteration_limit": budget,
            "authorization_mode": mode, "stability_gate_passed": source["decision"]["eligible"],
            "convergence_verified": False if source["accepted_unresolved"] else None,
            "training_performed": False, "features_extracted": False, "backbone_loaded": False,
            "manifest_fingerprint": reference["summary"]["manifest_fingerprint"],
            "weights_sha256": reference["summary"]["weights_sha256"]}
    run.result({**base, "complete": False, "phase": "freeze_saved_heads", "test_evaluated": False})
    shutil.copytree(reference["path"] / "artifacts/manifests", run.path / "artifacts/manifests")
    for name in source["hashes"]:
        if "/heads/" not in name:
            target = run.path / "artifacts/source_convergence" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source["path"] / name, target)
    decision_path = run.path / "artifacts/finalization_decision.json"
    shutil.copy2(source["path"] / "artifacts/finalization_decision.json", decision_path)
    lock = {"version": 1, "final_iteration_limit": budget, "head_source_run": source["id"],
            "reference_250_run": reference["id"], "manifest_fingerprint": base["manifest_fingerprint"],
            "config_sha256": hash_json(config), "decision_sha256": digest_file(decision_path),
            "selection_inputs": ["saved_train_val_selection_only"], "new_test_inference_before_lock": False,
            "training_performed": False, "seeds": {}}
    head_manifest = []
    for (seed, method), entry in source["heads"].items():
        path = run.path / entry["relative"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source["path"] / entry["relative"], path)
        if digest_file(path) != entry["sha256"]:
            raise ValueError("Copied head is not byte-identical to the saved head")
        row = entry["selection"]
        lock["seeds"].setdefault(str(seed), {})[method] = {
            "radius": row["radius"], "lambda": row["lambda"], "validation_score": row["validation_score"],
            "selected_head": entry["relative"], "selected_head_sha256": entry["sha256"]}
        head_manifest.append({"seed": seed, "method": method, "source_head": entry["relative"],
                              "sha256": entry["sha256"], "selection": row})
    write_json(run.path / "artifacts/frozen_head_manifest.json", {"head_source_run": source["id"],
        "head_count": len(head_manifest), "heads": head_manifest, "source_files_sha256": source["hashes"]})
    if source["accepted_unresolved"]:
        acceptance_path = run.path / "artifacts/convergence_acceptance.json"
        acceptance = {"accepted_unresolved_convergence": True, "evaluation_only": True, "training_permitted": False,
            "head_budget": budget, "head_source_run": source["id"], "source_decision_sha256": lock["decision_sha256"],
            "accepted_at_utc": run.record["started_at_utc"],
            "authorization": "Explicit user request and --accept-unresolved-convergence; preserve the failed diagnostic without changing its criteria or outcome.",
            "failed_head_count": sum(not row["eligible"] for row in source["decision"]["checks"]),
            "selected_head_sha256": {seed: {method: row["selected_head_sha256"] for method, row in methods.items()}
                                     for seed, methods in lock["seeds"].items()}}
        write_json(acceptance_path, acceptance)
        lock["authorization"] = {"mode": mode, "acceptance_sha256": digest_file(acceptance_path)}
    lock_path = run.path / "artifacts/final_selection_lock.json"
    write_json(lock_path, lock)
    lock_sha = digest_file(lock_path)
    validate_final_lock(run, reference, lock_sha)
    run.event("final_heads_locked", sha256=lock_sha, final_budget=budget, head_count=len(head_manifest),
              head_source_run=source["id"], training_performed=False, authorization_mode=mode)
    writer = None
    if qualitative_per_class or qualitative_disagreements:
        from .qualitative import QualitativeWriter
        writer = QualitativeWriter(config, run, reference, qualitative_per_class, qualitative_disagreements)
    run.result({**base, "complete": False, "phase": "final_test", "test_evaluated": False})
    final = evaluate_locked_heads(config, run, device, reference, lock_sha, writer)
    _verify_source(source)
    _check_snapshot(run)
    summary = {**base, "complete": True, "phase": "complete", "finalization_status": "evaluated",
               "test_evaluated": True, "final_evaluation_complete": True, "test_features_reused": len(reference["settings"]["seeds"]),
               "copied_saved_heads": len(head_manifest), "seeds": reference["settings"]["seeds"],
               "final_selection_lock_sha256": lock_sha, "final_test_results": final,
               "qualitative": final.get("qualitative", {"status": "not_requested"}),
               "outputs": ["results/final_test/", "results/qualitative/", "artifacts/frozen_head_manifest.json",
                           "artifacts/final_selection_lock.json", "artifacts/finalization_decision.json",
                           "artifacts/convergence_acceptance.json", "artifacts/source_convergence/"]}
    run.result(summary)
    return summary


def run_frozen_evaluation(config, run, device, source_id, budget, accept_unresolved, per_class, disagreements):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("평가 작업은 sbatch slurm_script/submit_final_evaluation.sh로 제출하세요.")
    from .environment import validate_environment
    validate_environment(config)
    source = prepare_frozen_source(config, source_id, budget, accept_unresolved)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(source["reference"]["settings"]["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = _json(source["reference"]["path"] / f"artifacts/features_{source['reference']['settings']['seeds'][0]}_train.json")["metadata"]["spec"]
    if original["torch_version"] != torch.__version__ or device.startswith("cuda") and original["device"] != torch.cuda.get_device_name(device):
        raise ValueError("Saved head environment/GPU differs from the evaluation runtime")
    return execute_frozen_evaluation(config, run, device, source, per_class, disagreements)

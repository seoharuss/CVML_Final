"""Explicit experimental defaults; selection never reads test performance."""
import copy
import math
import os


def experiment_settings(config, pilot=False):
    if "experiment" not in config:
        raise ValueError("config에 experiment 설정이 없습니다. configs/server.json을 참고하세요.")
    settings = copy.deepcopy(config["experiment"])
    for key in ("image_size", "background_pairs", "batch_size", "cpu_threads",
                "feature_checkpoint_batches", "head_max_iter", "head_history_size", "bootstrap_samples"):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError(f"experiment.{key}는 양의 정수여야 합니다.")
    if settings["image_size"] % 14:
        raise ValueError("실험 image_size는 14의 배수여야 합니다.")
    if type(settings.get("num_workers")) is not int or settings["num_workers"] < 0:
        raise ValueError("num_workers는 0 이상의 정수여야 합니다.")
    seeds = settings.get("seeds", [])
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds는 서로 다른 0 이상 2^32 미만 정수 목록이어야 합니다.")
    for key, minimum in (("head_norms", 1e-6), ("lambdas", 0)):
        values = settings.get(key, [])
        if not values or any(type(v) not in (int, float) or not math.isfinite(v) or v < minimum for v in values):
            raise ValueError(f"experiment.{key} 범위가 잘못되었습니다.")
        settings[key] = sorted(set(float(v) for v in values))
    if 0.0 not in settings["lambdas"]:
        raise ValueError("lambdas에는 0이 포함되어야 합니다.")
    confidence = settings.get("bootstrap_confidence")
    if type(confidence) not in (int, float) or not 0 < confidence < 1:
        raise ValueError("bootstrap_confidence는 0과 1 사이여야 합니다.")
    allocated = os.environ.get("SLURM_CPUS_PER_GPU") or os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated and settings["num_workers"] + settings["cpu_threads"] > int(allocated):
        raise ValueError("num_workers + cpu_threads가 Slurm CPU 할당을 초과합니다.")
    settings["mode"] = "pilot" if pilot else "full"
    settings["selection_metric"] = "mean(original_macro_accuracy,background_macro_accuracy)"
    settings["feature_dtype"] = "float32"
    settings["head_dtype"] = "float64"
    settings["resize"] = "PIL bicubic RGB; nearest raw trimap; direct square resize"
    if pilot:
        settings.update(background_pairs=1, seeds=seeds[:1], head_max_iter=min(settings["head_max_iter"], 60),
                        head_norms=settings["head_norms"][:2], lambdas=settings["lambdas"][:3],
                        bootstrap_samples=min(settings["bootstrap_samples"], 100), num_workers=0)
    return settings

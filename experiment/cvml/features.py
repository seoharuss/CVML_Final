"""Frozen DINO features with deterministic, verified, resumable NAS caches."""
import hashlib
import json
import time
import numpy as np
from PIL import __version__ as pillow_version

from .common import ROOT, digest_file, hash_json, resolve_path, write_json
from .views import BackgroundViews, make_donor_plan

FAMILIES = {"cls": 0, "global": 1, "foreground": 2}


def _chunk_hash(array, start, stop):
    return hashlib.sha256(np.ascontiguousarray(array[start:stop]).tobytes()).hexdigest()


def extract_features(config, settings, model, device, sources, donors, split, seed,
                     manifest_fingerprint, weights_sha256, run=None, feature_dim=384):
    import torch
    from torch.utils.data import DataLoader

    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Feature extraction requires a frozen eval backbone")
    plan = make_donor_plan(sources, donors, settings["background_pairs"], seed, split)
    dataset = BackgroundViews(sources, donors, plan, resolve_path(config["data"]["pet_root"]),
                              resolve_path(config["data"]["dtd_root"]), settings["image_size"])
    spec = {"version": "foreground-features-v1", "manifest": manifest_fingerprint,
            "sources": hash_json(sources), "donors": hash_json(donors), "plan": hash_json(plan),
            "seed": seed, "split": split, "size": settings["image_size"], "pairs": settings["background_pairs"],
            "batch_size": settings["batch_size"],
            "dim": feature_dim, "dtype": "float32", "resize": settings["resize"],
            "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "model_commit": config["model"]["repo_commit"], "weights_sha256": weights_sha256,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__, "pillow_version": pillow_version,
            "math": {"deterministic": torch.are_deterministic_algorithms_enabled(),
                     "float32_matmul_precision": torch.get_float32_matmul_precision(),
                     "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                     "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                     "cpu_threads": torch.get_num_threads()},
            "environment": config.get("environment", {}),
            "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
            "implementation": {name: digest_file(ROOT / "cvml" / name)
                               for name in ("views.py", "features.py", "model.py")}}
    key = hash_json(spec)
    directory = resolve_path(config["paths"]["cache"]) / "features" / key
    directory.mkdir(parents=True, exist_ok=True)
    array_path, metadata_path = directory / "features.npy", directory / "metadata.json"
    shape = (len(sources), dataset.views, len(FAMILIES), feature_dim)
    total = len(dataset)
    started = time.perf_counter()
    reused = False
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if metadata["spec"] != spec or metadata["key"] != key:
            raise ValueError("Feature cache metadata changed")
        array = np.load(array_path, mmap_mode="r" if metadata["complete"] else "r+", allow_pickle=False)
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError("Feature cache shape/dtype mismatch")
        done = metadata["completed_views"]
        if type(done) is not int or not 0 <= done <= total:
            raise ValueError("Invalid feature cache cursor")
        flat = array.reshape(total, len(FAMILIES), feature_dim)
        cursor = 0
        for chunk in metadata["chunks"]:
            if chunk["start"] != cursor or not cursor < chunk["stop"] <= done:
                raise ValueError("Invalid feature checkpoint boundaries")
            if _chunk_hash(flat, cursor, chunk["stop"]) != chunk["sha256"]:
                raise ValueError("Feature checkpoint checksum mismatch")
            cursor = chunk["stop"]
        if cursor != done:
            raise ValueError("Feature checkpoint cursor is not committed")
        if metadata["complete"]:
            if done != total or digest_file(array_path) != metadata["features_sha256"]:
                raise ValueError("Completed feature cache checksum mismatch")
            reused = True
    else:
        # No committed metadata means a prior creation never reached a checkpoint.
        array = np.lib.format.open_memmap(array_path, mode="w+", dtype=np.float32, shape=shape)
        flat = array.reshape(total, len(FAMILIES), feature_dim)
        done = 0
        metadata = {"key": key, "spec": spec, "complete": False, "completed_views": 0,
                    "chunks": [], "eligible": [False] * len(sources),
                    "patch_counts": [0] * len(sources), "foreground_pixels": [0] * len(sources)}
        write_json(metadata_path, metadata)
    if not reused:
        eligible = np.asarray(metadata["eligible"], dtype=bool)
        counts = np.asarray(metadata["patch_counts"], dtype=np.int32)
        areas = np.asarray(metadata["foreground_pixels"], dtype=np.int32)
        checkpoint = done
        worker_options = {"multiprocessing_context": "spawn"} if settings["num_workers"] else {}
        loader = DataLoader(dataset, batch_size=settings["batch_size"], sampler=range(done, total),
                            num_workers=settings["num_workers"], pin_memory=device.startswith("cuda"),
                            generator=torch.Generator().manual_seed(seed), **worker_options)
        mean = torch.tensor(spec["normalization"]["mean"], device=device).reshape(1, 3, 1, 1)
        std = torch.tensor(spec["normalization"]["std"], device=device).reshape(1, 3, 1, 1)

        def commit():
            nonlocal checkpoint
            for name, expected in spec["implementation"].items():
                if digest_file(ROOT / "cvml" / name) != expected:
                    raise ValueError("Extraction code changed during the batch; checkpoint was not committed")
            if done > checkpoint:
                array.flush()
                metadata["chunks"].append({"start": checkpoint, "stop": done,
                                            "sha256": _chunk_hash(flat, checkpoint, done)})
                checkpoint = done
            metadata.update(completed_views=done, eligible=eligible.tolist(), patch_counts=counts.tolist(),
                            foreground_pixels=areas.tolist(), complete=done == total)
            if done == total:
                metadata["features_sha256"] = digest_file(array_path)
            write_json(metadata_path, metadata)

        print(f"features seed={seed} split={split}: {done}/{total}", flush=True)
        try:
            for batch_index, batch in enumerate(loader, 1):
                source_indices = batch["source_index"].numpy()
                view_indices = batch["view_index"].numpy()
                positions = source_indices * dataset.views + view_indices
                if not np.array_equal(positions, np.arange(done, done + len(positions))):
                    raise ValueError("Feature loader changed occurrence order")
                images = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True) / 255
                weights = batch["weights"].to(device=device, dtype=torch.float32, non_blocking=True)
                with torch.inference_mode():
                    output = model.forward_features((images - mean) / std)
                    cls, patches = output["x_norm_clstoken"], output["x_norm_patchtokens"]
                    expected_patches = (settings["image_size"] // 14) ** 2
                    if cls.shape != (len(images), feature_dim) or patches.shape != (len(images), expected_patches, feature_dim):
                        raise ValueError("Unexpected DINO feature dimensions")
                    features = torch.stack((cls, patches.mean(1), (patches * weights[..., None]).sum(1)), dim=1)
                    if not torch.isfinite(features).all().item():
                        raise ValueError("Non-finite extracted features")
                end = done + len(positions)
                flat[done:end] = features.cpu().numpy()
                eligible[source_indices] = batch["eligible"].numpy()
                counts[source_indices] = batch["patch_count"].numpy()
                areas[source_indices] = batch["foreground_pixels"].numpy()
                done = end  # Advance only after all feature families and metadata were written.
                if batch_index % settings["feature_checkpoint_batches"] == 0:
                    commit()
                    print(f"features seed={seed} split={split}: {done}/{total}", flush=True)
        finally:
            commit()
    if run is not None:
        run.event("feature_cache", seed=seed, split=split, cache_key=key, reused=reused,
                  completed_views=metadata["completed_views"], seconds=time.perf_counter() - started)
    if not metadata["complete"]:
        raise ValueError("Incomplete feature extraction")
    return {"features": array, "eligible": np.asarray(metadata["eligible"], dtype=bool),
            "patch_counts": np.asarray(metadata["patch_counts"]),
            "foreground_pixels": np.asarray(metadata["foreground_pixels"]),
            "sources": sources, "plan": plan, "key": key, "metadata": metadata,
            "path": str(directory), "reused": reused}


def family_features(cache, family, foreground_only=False, original_only=False):
    indices = np.flatnonzero(cache["eligible"]) if foreground_only else np.arange(len(cache["sources"]))
    features = np.asarray(cache["features"][indices, :, FAMILIES[family], :])
    if original_only:
        features = features[:, :1]
    labels = np.asarray([cache["sources"][index]["class_id"] for index in indices], dtype=np.int64)
    return features, labels, indices

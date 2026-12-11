"""Class-centered fixed-norm heads and conditional background regularization."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .common import digest_file, hash_json, write_json, write_npz

IMPLEMENTATION_SHA256 = digest_file(Path(__file__))


def array_hash(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(str((array.shape, array.dtype.str)).encode() + array.tobytes()).hexdigest()


def background_covariance(features):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 3 or not len(features) or features.shape[1] < 3 or features.shape[1] % 2 != 1:
        raise ValueError("Covariance needs nonempty original + independent background pairs")
    differences = features[:, 1::2] - features[:, 2::2]
    flat = differences.reshape(-1, features.shape[-1])
    covariance = flat.T @ flat / (2 * len(flat))
    if not np.isfinite(covariance).all():
        raise ValueError("Non-finite background covariance")
    return (covariance + covariance.T) / 2


def rotate_covariance(covariance, seed):
    covariance = np.asarray(covariance, dtype=np.float64)
    dimension = len(covariance)
    if covariance.shape != (dimension, dimension) or not dimension:
        raise ValueError("Covariance must be a nonempty square matrix")
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=covariance.shape))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    q *= signs
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1
    rotated = q @ covariance @ q.T
    rotated = (rotated + rotated.T) / 2
    eigenvalues = np.linalg.eigvalsh(covariance)
    scale = max(float(np.linalg.norm(covariance)), np.finfo(np.float64).tiny)
    if eigenvalues[0] < -scale * 1e-8:
        raise ValueError("Background covariance is not positive semidefinite")
    if not np.allclose(np.linalg.eigvalsh(rotated), eigenvalues, rtol=1e-8, atol=scale * 1e-10):
        raise ValueError("Rotation changed the covariance spectrum")
    if not np.allclose(q.T @ q, np.eye(dimension), rtol=1e-8, atol=1e-10):
        raise ValueError("Rotation is not orthogonal")
    isotropic = np.eye(dimension) * np.trace(covariance) / dimension
    report = {"trace": float(np.trace(covariance)), "rotated_trace": float(np.trace(rotated)),
              "eigenvalues": eigenvalues.tolist(), "zero_covariance": bool(not np.any(covariance)),
              "isotropic": bool(np.linalg.norm(covariance - isotropic) / scale < 1e-8),
              "relative_rotation_change": float(np.linalg.norm(rotated - covariance) / scale)}
    return rotated, q, report


def _check_head(weight, bias, classes, dimension, radius):
    if weight.shape != (classes, dimension) or bias.shape != (classes,):
        raise ValueError("Unexpected classifier dimensions")
    if not np.isfinite(weight).all() or not np.isfinite(bias).all():
        raise ValueError("Non-finite classifier")
    if not np.allclose(weight.mean(0), 0, atol=1e-9) or not np.isclose(bias.mean(), 0, atol=1e-9):
        raise ValueError("Classifier is not class-centered")
    if not np.isclose(np.linalg.norm(weight), radius, rtol=1e-8, atol=1e-9):
        raise ValueError("Classifier norm differs from the chosen radius")


def fit_head(features, labels, classes, radius, regularization, covariance, seed, settings,
             device="cpu", cache_root=None, training_fingerprint=None):
    import torch
    import torch.nn.functional as functional

    if digest_file(Path(__file__)) != IMPLEMENTATION_SHA256:
        raise ValueError("Classifier code changed during the batch")

    features = np.asarray(features)
    labels = np.asarray(labels, dtype=np.int64)
    if features.ndim != 3 or not len(features) or len(labels) != len(features):
        raise ValueError("Expected source x occurrence x feature training data")
    if classes < 2 or set(labels.tolist()) != set(range(classes)):
        raise ValueError("Every class must have at least one training source")
    if radius <= 0 or regularization < 0 or not np.isfinite(features).all():
        raise ValueError("Invalid classifier inputs")
    dimension = features.shape[-1]
    covariance = np.zeros((dimension, dimension)) if covariance is None else np.asarray(covariance, dtype=np.float64)
    if covariance.shape != (dimension, dimension) or not np.isfinite(covariance).all():
        raise ValueError("Invalid classifier covariance")
    spec = {"version": "centered-sphere-lbfgs-v1", "training": training_fingerprint or array_hash(features),
            "labels": array_hash(labels), "shape": list(features.shape), "classes": classes,
            "radius": radius, "lambda": regularization, "covariance": array_hash(covariance), "seed": seed,
            "max_iter": settings["head_max_iter"], "history_size": settings["head_history_size"],
            "dtype": "float64", "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
            "deterministic": torch.are_deterministic_algorithms_enabled(), "cpu_threads": torch.get_num_threads(),
            "implementation": IMPLEMENTATION_SHA256}
    key = hash_json(spec)
    directory = Path(cache_root) / key if cache_root is not None else None
    if directory is not None and (directory / "metadata.json").is_file():
        metadata = json.loads((directory / "metadata.json").read_text())
        path = directory / "head.npz"
        if metadata["spec"] != spec or digest_file(path) != metadata["sha256"]:
            raise ValueError("Classifier cache checksum mismatch")
        with np.load(path, allow_pickle=False) as saved:
            weight, bias = saved["weight"].copy(), saved["bias"].copy()
        _check_head(weight, bias, classes, dimension, radius)
        return {"weight": weight, "bias": bias, "key": key, "info": {**metadata["fit"], "reused": True}}

    started = time.perf_counter()
    x = torch.as_tensor(np.ascontiguousarray(features.reshape(-1, dimension)), dtype=torch.float64, device=device)
    y = torch.as_tensor(np.repeat(labels, features.shape[1]), dtype=torch.long, device=device)
    c = torch.as_tensor(covariance, dtype=torch.float64, device=device)
    generator = np.random.default_rng(seed)
    direction = torch.nn.Parameter(torch.tensor(generator.normal(size=(classes, dimension)), dtype=torch.float64, device=device))
    intercept = torch.nn.Parameter(torch.zeros(classes, dtype=torch.float64, device=device))
    optimizer = torch.optim.LBFGS([direction, intercept], lr=1.0, max_iter=settings["head_max_iter"],
                                  history_size=settings["head_history_size"], line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-7, tolerance_change=1e-10)
    best = {"objective": float("inf")}

    def parameters():
        centered = direction - direction.mean(0, keepdim=True)
        weight = radius * centered / torch.linalg.vector_norm(centered).clamp_min(1e-12)
        return weight, intercept - intercept.mean()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        weight, bias = parameters()
        # Equal occurrence means = equal source means because all sources have V occurrences.
        cross_entropy = functional.cross_entropy(x @ weight.T + bias, y)
        penalty = ((weight @ c) * weight).sum().clamp_min(0) / (radius * radius) if regularization else weight.sum() * 0
        loss = cross_entropy + regularization * penalty
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite classifier objective")
        loss.backward()
        if not torch.isfinite(direction.grad).all().item() or not torch.isfinite(intercept.grad).all().item():
            raise ValueError("Non-finite classifier gradient")
        value = loss.item()
        if value < best["objective"]:
            best.update(objective=value, cross_entropy=cross_entropy.item(), penalty=penalty.item(),
                        weight=weight.detach().clone(), bias=bias.detach().clone(),
                        gradient_max=max(direction.grad.abs().max().item(), intercept.grad.abs().max().item()))
        return loss

    optimizer.step(closure)
    closure()
    weight, bias = best.pop("weight").cpu().numpy(), best.pop("bias").cpu().numpy()
    _check_head(weight, bias, classes, dimension, radius)
    if digest_file(Path(__file__)) != IMPLEMENTATION_SHA256:
        raise ValueError("Classifier code changed during fitting; result was not cached")
    state = optimizer.state[direction]
    info = {**best, "iterations": int(state.get("n_iter", 0)), "evaluations": int(state.get("func_evals", 0)),
            "iteration_limit_reached": int(state.get("n_iter", 0)) >= settings["head_max_iter"],
            "seconds": time.perf_counter() - started, "radius": radius, "lambda": regularization,
            "actual_norm": float(np.linalg.norm(weight)), "reused": False}
    if directory is not None:
        path = directory / "head.npz"
        write_npz(path, weight=weight, bias=bias)
        write_json(directory / "metadata.json", {"spec": spec, "fit": info, "sha256": digest_file(path)})
    return {"weight": weight, "bias": bias, "key": key, "info": info}


def predict_head(head, features, labels, device="cpu", batch_size=4096):
    import torch

    features = np.asarray(features)
    labels = np.asarray(labels, dtype=np.int64)
    n, views, dimension = features.shape
    if not n or len(labels) != n:
        raise ValueError("Empty or mismatched prediction population")
    weight = torch.as_tensor(head["weight"], dtype=torch.float64, device=device)
    bias = torch.as_tensor(head["bias"], dtype=torch.float64, device=device)
    flat = features.reshape(-1, dimension)
    targets = np.repeat(labels, views)
    outputs = {key: [] for key in ("prediction", "true_probability", "confidence", "nll")}
    with torch.inference_mode():
        for start in range(0, len(flat), batch_size):
            stop = min(start + batch_size, len(flat))
            x = torch.as_tensor(np.ascontiguousarray(flat[start:stop]), dtype=torch.float64, device=device)
            logits = x @ weight.T + bias
            log_probability = logits.log_softmax(-1)
            target = torch.as_tensor(targets[start:stop], device=device)
            true_log = log_probability.gather(1, target[:, None]).squeeze(1)
            outputs["prediction"].append(logits.argmax(-1).cpu().numpy())
            outputs["true_probability"].append(true_log.exp().cpu().numpy())
            outputs["confidence"].append(log_probability.max(-1).values.exp().cpu().numpy())
            outputs["nll"].append((-true_log).cpu().numpy())
    result = {key: np.concatenate(value).reshape(n, views) for key, value in outputs.items()}
    result["correct"] = result["prediction"] == labels[:, None]
    return result

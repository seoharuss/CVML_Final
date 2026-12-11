import os
import time
from pathlib import Path

from .common import digest_file, resolve_path, write_json
from .downloads import download, install_component


def model_paths(config):
    cache = resolve_path(config["paths"]["cache"])
    model = config["model"]
    return (cache / "repositories" / ("dinov2-" + model["repo_commit"]),
            cache / "weights" / "dinov2_vits14_pretrain.pth")


def prepare_model(config, run, offline=False, record_result=True):
    model = config["model"]
    commit = model["repo_commit"]
    source, weights = model_paths(config)
    archive = resolve_path(config["paths"]["cache"]) / "archives" / f"dinov2-{commit}.tar.gz"
    source_origin = download(f"https://codeload.github.com/facebookresearch/dinov2/tar.gz/{commit}",
                             archive, offline=offline)
    install_component(archive, source, f"dinov2-{commit}", source_origin)
    weights_origin = download(model["weights_url"], weights,
                              expected=model.get("expected_weights_sha256"), offline=offline)
    # Also pin the extracted code bytes, so local edits cannot masquerade as a commit.
    code_hashes = {p.relative_to(source).as_posix(): digest_file(p)
                   for p in sorted(source.rglob("*")) if p.is_file()
                   and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    if "hubconf.py" not in code_hashes:
        raise ValueError("DINO 저장소에 hubconf.py가 없습니다.")
    tree_receipt = source.parent / ("." + source.name + ".tree.json")
    if tree_receipt.exists():
        import json
        if json.loads(tree_receipt.read_text()) != code_hashes:
            raise ValueError("캐시의 DINO 소스가 기록된 commit 스냅샷과 다릅니다.")
    else:
        write_json(tree_receipt, code_hashes)
    provenance = {"name": model["name"], "repo_commit": commit,
                  "source": source_origin, "source_file_sha256": code_hashes,
                  "weights": weights_origin,
                  "weights_hash_note": "observed SHA256 unless expected_weights_sha256 is supplied",
                  "source_path": str(source), "weights_path": str(weights)}
    write_json(run.path / "artifacts" / "model_provenance.json", provenance)
    if record_result:
        run.result({"kind": "model_download", "model": model["name"], "repo_commit": commit,
                    "weights_sha256": weights_origin["sha256"], "forward_verified": False,
                    "next_stage": "smoke-model --device cuda:0"})
    return provenance


def load_frozen_model(config, device):
    """Load only the prepared local source/weights; never train the backbone."""
    os.environ["XFORMERS_DISABLED"] = "1"
    import torch
    source, weights = model_paths(config)
    if not (device == "cpu" or device.startswith("cuda:")):
        raise ValueError("device는 cpu 또는 cuda:번호 형식이어야 합니다.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다. doctor --require-cuda부터 확인하세요.")
    model = torch.hub.load(str(source), config["model"]["name"], source="local", pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.eval().to(device)
    return model


def smoke_model(config, run, device):
    provenance = prepare_model(config, run, offline=True, record_result=False)
    import torch
    torch.manual_seed(0)
    started = time.perf_counter()
    model = load_frozen_model(config, device)
    size = config["model"]["smoke_image_size"]
    load_seconds = time.perf_counter() - started
    x = torch.zeros((1, 3, size, size), device=device, dtype=torch.float32)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.forward_features(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    cls, patches = output["x_norm_clstoken"], output["x_norm_patchtokens"]
    if tuple(cls.shape) != (1, 384) or tuple(patches.shape) != (1, (size // 14) ** 2, 384):
        raise ValueError(f"예상과 다른 DINO 출력: {cls.shape}, {patches.shape}")
    if not torch.isfinite(cls).all().item() or not torch.isfinite(patches).all().item():
        raise ValueError("DINO 출력에 NaN/Inf가 있습니다.")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("backbone 고정 상태 오류")
    run.result({"kind": "model_smoke", "model": config["model"]["name"],
                "repo_commit": config["model"]["repo_commit"],
                "weights_sha256": provenance["weights"]["sha256"],
                "device": device, "input": "synthetic_zero_tensor; not dataset evaluation",
                "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
                "torch_version": torch.__version__, "torch_cuda_runtime": torch.version.cuda,
                "image_size": size, "dtype": "float32", "cls_shape": list(cls.shape),
                "patch_shape": list(patches.shape), "frozen": True, "eval_mode": True,
                "load_seconds": load_seconds, "first_forward_seconds": elapsed,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                if device.startswith("cuda") else None,
                "benchmark_accuracy": None, "training_performed": False})

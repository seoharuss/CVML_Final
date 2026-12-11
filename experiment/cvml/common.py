import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest_file(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(json_bytes(value))
    os.replace(temporary, path)


def hash_json(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def write_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def resolve_path(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_config(path):
    path = resolve_path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("지원하지 않는 config schema_version입니다.")
    data, model = config["data"], config["model"]
    if not 0 < data["pet_val_fraction"] < 1:
        raise ValueError("pet_val_fraction은 0과 1 사이여야 합니다.")
    if type(data["split_seed"]) is not int:
        raise ValueError("split_seed는 정수여야 합니다.")
    if type(data["dtd_partition"]) is not int or not 1 <= data["dtd_partition"] <= 10:
        raise ValueError("DTD partition은 1~10 정수여야 합니다.")
    if data["image_validation"] not in {"all", "none"}:
        raise ValueError("image_validation은 all 또는 none이어야 합니다.")
    if model["name"] != "dinov2_vits14":
        raise ValueError("현재 준비 코드는 registers 없는 dinov2_vits14용입니다.")
    commit = model["repo_commit"]
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("DINO 소스는 전체 40자리 commit으로 고정해야 합니다.")
    size = model["smoke_image_size"]
    if type(size) is not int or size <= 0 or size % 14:
        raise ValueError("smoke_image_size는 양의 14 배수여야 합니다.")
    sha = model.get("expected_weights_sha256")
    if sha is not None and (len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
        raise ValueError("expected_weights_sha256 형식이 잘못되었습니다.")
    return config


def code_files():
    files = [ROOT / "run.py", ROOT / "README.md", ROOT / "PROTOCOL.md"]
    for folder in ("cvml", "scripts", "slurm_script", "requirements", "configs", "tests"):
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts and p.suffix != ".pyc")
    return sorted(p for p in files if p.is_file())

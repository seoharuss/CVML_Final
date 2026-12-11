import csv
import hashlib
import io
import json
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from .common import digest_file, json_bytes, resolve_path, write_json
from .downloads import download, install_component

RESOURCES = (
    ("pet_images", "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
     "5c4f3ee8e5d25df40f4fd59a7f44e54c", "images"),
    ("pet_annotations", "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz",
     "95a8c909bbe2e81eed6a22bccdf3f68f", "annotations"),
    ("dtd", "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz",
     "fff73e5086ae6bdbea199a49dfb8a4c1", "dtd"),
)


def parse_pet(path):
    rows, seen = [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4 or not re.fullmatch(r"[A-Za-z_]+_[0-9]+", parts[0]):
            raise ValueError(f"Pet 목록 형식 오류: {path}: {line}")
        image_id, class_id, species_id, breed_id = parts
        if image_id in seen:
            raise ValueError(f"중복 Pet source ID: {image_id}")
        class_id, species_id, breed_id = map(int, (class_id, species_id, breed_id))
        if not 1 <= class_id <= 37 or species_id not in {1, 2} or breed_id < 1:
            raise ValueError(f"Pet label 범위 오류: {line}")
        seen.add(image_id)
        rows.append({"source_id": image_id, "class_id": class_id - 1,
                     "class_name": image_id.rsplit("_", 1)[0],
                     "species_id": species_id, "breed_id": breed_id})
    if not rows:
        raise ValueError(f"빈 Pet 목록: {path}")
    return rows


def stratified_split(rows, fraction, seed):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["class_id"]].append(row)
    train, val = [], []
    for class_id, members in sorted(grouped.items()):
        members = sorted(members, key=lambda x: x["source_id"])
        if len(members) < 2:
            raise ValueError(f"학습/검증 분할에 부족한 클래스: {class_id}")
        # A separate RNG per class makes order and unrelated classes irrelevant.
        rng = random.Random(f"pet-split-v1:{seed}:{class_id}")
        rng.shuffle(members)
        n_val = min(len(members) - 1, max(1, int(len(members) * fraction + 0.5)))
        val.extend(members[:n_val])
        train.extend(members[n_val:])
    return (sorted(train, key=lambda x: x["source_id"]),
            sorted(val, key=lambda x: x["source_id"]))


def parse_dtd(path):
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if not item:
            continue
        p = PurePosixPath(item)
        if (p.is_absolute() or ".." in p.parts or "\\" in item or len(p.parts) != 2
                or p.suffix.lower() != ".jpg"):
            raise ValueError(f"DTD 목록 경로 오류: {item}")
        items.append(item)
    if not items or len(set(items)) != len(items):
        raise ValueError(f"DTD 목록이 비었거나 중복이 있습니다: {path}")
    return sorted(items)


def assert_disjoint(named_sets):
    names = list(named_sets)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = named_sets[left] & named_sets[right]
            if overlap:
                raise ValueError(f"분할 중복: {left}/{right}, 예: {sorted(overlap)[:3]}")


def verify_pet_image(image_path, mask_path):
    from PIL import Image
    with Image.open(image_path) as image, Image.open(mask_path) as mask:
        image.load()
        mask.load()
        if image.size != mask.size or mask.mode not in {"L", "P", "I", "I;16"}:
            raise ValueError(f"Pet 이미지/trimap 크기 또는 모드 오류: {image_path}")
        # Keep raw palette indices. convert('L') can silently change labels.
        labels = set(mask.getdata())
        if not labels or not labels <= {1, 2, 3}:
            raise ValueError(f"Pet trimap 원시 label 오류: {mask_path}: {labels}")


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def prepare_data(config, run, offline=False):
    data_root = resolve_path(config["paths"]["data"])
    pet_root = resolve_path(config["data"]["pet_root"])
    dtd_root = resolve_path(config["data"]["dtd_root"])
    origins = {}
    for key, url, md5, folder in RESOURCES:
        archive = data_root / "archives" / (key + ".tar.gz")
        target = dtd_root if key == "dtd" else pet_root / folder
        if offline:
            if not target.is_dir():
                raise FileNotFoundError(f"오프라인 데이터 폴더 없음: {target}")
            # An existing directory alone is not proof of an official archive checksum.
            origins[key] = {"url": url, "archive_checksum_verified_this_run": False,
                            "mode": "existing_files_hashed"}
        else:
            origin = download(url, archive, expected=md5, algorithm="md5")
            install_component(archive, target, folder, origin)
            origins[key] = {**origin, "archive_checksum_verified_this_run": True}
    write_json(run.path / "artifacts" / "dataset_sources.json", origins)
    return build_manifests(config, run)


def build_manifests(config, run, *, expected_pet=(3680, 3669, 37), expected_dtd=(1880, 47)):
    """Private count overrides exist only for small integration-test fixtures."""
    pet_root = resolve_path(config["data"]["pet_root"])
    dtd_root = resolve_path(config["data"]["dtd_root"])
    cfg = config["data"]
    trainval = parse_pet(pet_root / "annotations/trainval.txt")
    test = parse_pet(pet_root / "annotations/test.txt")
    if (len(trainval), len(test)) != expected_pet[:2]:
        raise ValueError(f"Pet 공식 목록 수 불일치: trainval={len(trainval)}, test={len(test)}")
    assert_disjoint({"pet_trainval": {r["source_id"] for r in trainval},
                     "pet_test": {r["source_id"] for r in test}})
    class_map, reverse_names, breed_map = {}, {}, {}
    for row in trainval + test:
        k, name = row["class_id"], row["class_name"]
        pair = (row["species_id"], row["breed_id"])
        if (k in class_map and class_map[k] != name) or (name in reverse_names and reverse_names[name] != k):
            raise ValueError("Pet class ID와 품종명이 일관되지 않습니다.")
        if k in breed_map and breed_map[k] != pair:
            raise ValueError("Pet species/breed ID가 일관되지 않습니다.")
        class_map[k], reverse_names[name], breed_map[k] = name, k, pair
    expected_classes = set(range(expected_pet[2]))
    for name, rows in (("trainval", trainval), ("test", test)):
        if {r["class_id"] for r in rows} != expected_classes:
            raise ValueError(f"Pet {name} 클래스 집합 오류")
    train, val = stratified_split(trainval, cfg["pet_val_fraction"], cfg["split_seed"])
    pet_splits = {"train": train, "val": val, "test": sorted(test, key=lambda r: r["source_id"])}
    donor_splits = {split: parse_dtd(dtd_root / "labels" / f"{split}{cfg['dtd_partition']}.txt")
                    for split in ("train", "val", "test")}
    assert_disjoint({k: set(v) for k, v in donor_splits.items()})
    for split, items in donor_splits.items():
        if len(items) != expected_dtd[0] or len({x.split('/')[0] for x in items}) != expected_dtd[1]:
            raise ValueError(f"DTD {split} 공식 이미지/종류 수 불일치")
    donor_classes = [set(x.split('/')[0] for x in items) for items in donor_splits.values()]
    if any(classes != donor_classes[0] for classes in donor_classes):
        raise ValueError("DTD split 간 텍스처 종류가 다릅니다.")

    payloads, counts = {}, {}
    validate_images = cfg["image_validation"] == "all"
    for split, rows in pet_splits.items():
        output = []
        for index, row in enumerate(rows):
            image = pet_root / "images" / (row["source_id"] + ".jpg")
            mask = pet_root / "annotations/trimaps" / (row["source_id"] + ".png")
            if validate_images:
                verify_pet_image(image, mask)
            output.append({**row, "dataset": "pet", "split": split,
                           "image": image.relative_to(pet_root).as_posix(),
                           "trimap": mask.relative_to(pet_root).as_posix(),
                           "image_sha256": digest_file(image), "trimap_sha256": digest_file(mask)})
            if (index + 1) % 500 == 0:
                print(f"Pet {split}: {index + 1}/{len(rows)} 검사", flush=True)
        payloads[f"pet_{split}.csv"] = csv_bytes(output)
        counts[f"pet_{split}"] = {"images": len(rows), "per_class": dict(sorted(Counter(
            r["class_id"] for r in rows).items()))}
    for split, items in donor_splits.items():
        output = []
        for index, item in enumerate(items):
            image = dtd_root / "images" / item
            if validate_images:
                from PIL import Image
                with Image.open(image) as im:
                    im.load()
            # Texture class labels are deliberately absent from model-input manifests.
            output.append({"donor_id": item, "dataset": "dtd", "split": split,
                           "image": "images/" + item, "image_sha256": digest_file(image)})
            if (index + 1) % 500 == 0:
                print(f"DTD {split}: {index + 1}/{len(items)} 검사", flush=True)
        payloads[f"dtd_{split}.csv"] = csv_bytes(output)
        counts[f"dtd_{split}"] = {"images": len(items)}
    metadata_hashes = {}
    for prefix, root, names in (("pet", pet_root, ["annotations/trainval.txt", "annotations/test.txt"]),
                                ("dtd", dtd_root, [f"labels/{s}{cfg['dtd_partition']}.txt"
                                                   for s in ("train", "val", "test")])):
        for name in names:
            metadata_hashes[f"{prefix}/{name}"] = digest_file(root / name)
    payloads["classes.json"] = json_bytes({str(k): v for k, v in sorted(class_map.items())})
    split_spec = {"protocol_version": "pet-dtd-splits-v1", "split_seed": cfg["split_seed"],
                  "pet_val_fraction": cfg["pet_val_fraction"], "dtd_partition": cfg["dtd_partition"],
                  "metadata_sha256": metadata_hashes,
                  "trimap_labels": {"foreground": 1, "background": 2, "uncertain_border": 3},
                  "image_validation": cfg["image_validation"], "counts": counts,
                  "test_access": "file_integrity_and_split_membership_only; no model evaluation"}
    payloads["split_spec.json"] = json_bytes(split_spec)
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in sorted(payloads.items())}
    fingerprint = hashlib.sha256(json_bytes(hashes)).hexdigest()
    target = resolve_path(config["paths"]["data"]) / "manifests" / fingerprint
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest_record = {"fingerprint": fingerprint, "files": hashes}
    if target.exists():
        if any(not (target / name).is_file() or digest_file(target / name) != sha
               for name, sha in hashes.items()):
            raise ValueError(f"기존 manifest 변조/손상: {target}")
        if (not (target / "manifest.json").is_file()
                or json.loads((target / "manifest.json").read_text()) != manifest_record):
            raise ValueError(f"기존 manifest 인덱스 변조/손상: {target}")
    else:
        with tempfile.TemporaryDirectory(prefix=".manifest-", dir=target.parent) as temporary:
            stage = Path(temporary) / "payload"
            stage.mkdir()
            for name, content in payloads.items():
                (stage / name).write_bytes(content)
            write_json(stage / "manifest.json", manifest_record)
            stage.rename(target)
    shutil.copytree(target, run.path / "artifacts" / "manifests")
    write_json(run.path / "artifacts" / "dataset_locations.json",
               {"pet": str(pet_root), "dtd": str(dtd_root)})
    summary = {"kind": "data_preparation", "manifest_fingerprint": fingerprint,
               "manifest_directory": str(target), "counts": counts,
               "image_validation": cfg["image_validation"],
               "data_integrity_passed": validate_images,
               "eligibility_and_foreground_pooling": "computed_by_run-experiment"}
    run.result(summary)
    return summary

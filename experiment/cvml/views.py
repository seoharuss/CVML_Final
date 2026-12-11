"""Deterministic source-preserving background views and foreground patch weights."""
import csv
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .common import digest_file

PATCH_SIZE = 14


def read_manifests(directory):
    directory = Path(directory)
    receipt = json.loads((directory / "manifest.json").read_text())
    for name, expected in receipt["files"].items():
        if Path(name).name != name or digest_file(directory / name) != expected:
            raise ValueError("Manifest checksum mismatch")
    classes = json.loads((directory / "classes.json").read_text())
    if sorted(map(int, classes)) != list(range(len(classes))):
        raise ValueError("Class IDs must be contiguous from zero")
    sources, donors = {}, {}
    for split in ("train", "val", "test"):
        with (directory / f"pet_{split}.csv").open(newline="") as stream:
            sources[split] = list(csv.DictReader(stream))
        with (directory / f"dtd_{split}.csv").open(newline="") as stream:
            donors[split] = list(csv.DictReader(stream))
        for row in sources[split]:
            row["class_id"] = int(row["class_id"])
        for rows in (sources[split], donors[split]):
            if not rows or any(row["split"] != split for row in rows):
                raise ValueError("Invalid manifest split")
    for collection, key in ((sources, "source_id"), (donors, "donor_id")):
        seen = set()
        for split, rows in collection.items():
            ids = [row[key] for row in rows]
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError(f"Duplicate or overlapping {key}: {split}")
            seen.update(ids)
    return sources, donors, classes


def data_path(root, relative):
    root = Path(root).resolve()
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Dataset paths must be relative and remain inside their root")
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Dataset symlink escapes its root")
    return target


def make_donor_plan(sources, donors, pairs, seed, split):
    if not sources or not donors or pairs < 1:
        raise ValueError("Empty source/donor split or invalid pair count")
    if any(row["split"] != split for row in [*sources, *donors]):
        raise ValueError("Donors must belong to the source split")
    ids = sorted(row["donor_id"] for row in donors)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate donor IDs")
    plan = []
    for source in sources:
        rng = random.Random(f"background-pairs-v1:{seed}:{split}:{source['source_id']}")
        # Independent draws with replacement; duplicate occurrences are retained.
        plan.append([rng.choice(ids) for _ in range(2 * pairs)])
    return plan


def foreground_weights(mask, patch_size=PATCH_SIZE):
    mask = np.asarray(mask)
    if mask.ndim != 2 or any(size % patch_size for size in mask.shape):
        raise ValueError("Mask dimensions must be multiples of the patch size")
    if not np.isin(mask, [1, 2, 3]).all():
        raise ValueError("Trimap must contain raw labels 1, 2, or 3")
    h, w = mask.shape
    blocks = mask.reshape(h // patch_size, patch_size, w // patch_size, patch_size).transpose(0, 2, 1, 3)
    preserved = (blocks != 2).all(axis=(-2, -1))
    counts = (blocks == 1).sum(axis=(-2, -1)) * preserved
    weights = counts.astype(np.float32).reshape(-1)
    area = int(weights.sum())
    patches = int(np.count_nonzero(weights))
    if area:
        weights /= area
    return weights, patches, area


def compose_background(original, donor, mask):
    if original.shape != donor.shape or original.shape[1:] != mask.shape:
        raise ValueError("Image/donor/trimap shapes do not match")
    return np.ascontiguousarray(np.where((mask == 2)[None], donor, original), dtype=np.uint8)


class BackgroundViews:
    """Map-style DataLoader dataset. Labels and texture categories are not inputs."""

    def __init__(self, sources, donors, plan, pet_root, dtd_root, image_size):
        if len(sources) != len(plan) or not plan or not plan[0]:
            raise ValueError("Invalid donor plan")
        if any(len(row) != len(plan[0]) for row in plan):
            raise ValueError("Every source must have the same number of occurrences")
        self.sources, self.plan = sources, plan
        self.donors = {row["donor_id"]: row for row in donors}
        self.pet_root, self.dtd_root = pet_root, dtd_root
        self.image_size = image_size
        self.views = 1 + len(plan[0])
        if any(donor not in self.donors for row in plan for donor in row):
            raise ValueError("Donor plan references another split or an absent donor")

    def __len__(self):
        return len(self.sources) * self.views

    @lru_cache(maxsize=16)
    def source(self, index):
        row = self.sources[index]
        size = (self.image_size, self.image_size)
        with Image.open(data_path(self.pet_root, row["image"])) as image:
            rgb = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BICUBIC)).copy()
        with Image.open(data_path(self.pet_root, row["trimap"])) as image:
            # Do not convert palette masks to luminance.
            mask = np.asarray(image.resize(size, Image.Resampling.NEAREST)).copy()
        weights, count, area = foreground_weights(mask)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)), mask, weights, count, area

    @lru_cache(maxsize=128)
    def donor(self, donor_id):
        row = self.donors[donor_id]
        with Image.open(data_path(self.dtd_root, row["image"])) as image:
            rgb = np.asarray(image.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BICUBIC)).copy()
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

    def __getitem__(self, index):
        source_index, view_index = divmod(index, self.views)
        original, mask, weights, count, area = self.source(source_index)
        image = original if view_index == 0 else compose_background(
            original, self.donor(self.plan[source_index][view_index - 1]), mask)
        return {"image": image, "weights": weights, "eligible": bool(area),
                "patch_count": count, "foreground_pixels": area,
                "source_index": source_index, "view_index": view_index}


def pilot_subset(rows, per_class):
    counts, selected = {}, []
    for row in sorted(rows, key=lambda row: row["source_id"]):
        label = row["class_id"]
        if counts.get(label, 0) < per_class:
            selected.append(row)
            counts[label] = counts.get(label, 0) + 1
    return selected

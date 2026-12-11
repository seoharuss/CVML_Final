"""Per-source metrics and paired, class-stratified source bootstrap intervals."""
import csv
import os
from pathlib import Path

import numpy as np

METRICS = ("original_accuracy", "background_accuracy", "accuracy_drop", "prediction_flip_rate",
           "original_macro_accuracy", "background_macro_accuracy", "macro_accuracy_drop")


def source_scores(predictions):
    correct = np.asarray(predictions["correct"], dtype=np.float64)
    predicted = np.asarray(predictions["prediction"])
    if correct.ndim != 2 or correct.shape[1] < 2 or predicted.shape != correct.shape:
        raise ValueError("Evaluation requires original and background occurrences")
    original = correct[:, 0]
    background = correct[:, 1:].mean(1)
    flips = (predicted[:, 1:] != predicted[:, :1]).mean(1)
    return np.column_stack((original, background, original - background, flips))


def _groups(labels, classes):
    labels = np.asarray(labels)
    groups = [np.flatnonzero(labels == label) for label in range(classes)]
    if any(not len(group) for group in groups):
        raise ValueError("Every reported class needs at least one eligible source")
    return groups


def _aggregate(class_means, counts):
    weighted = np.average(class_means, axis=0, weights=counts)
    macro = class_means.mean(0)
    return np.r_[weighted, macro[:3]]


def metrics_from_scores(scores, labels, classes):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(labels), 4) or not np.isfinite(scores).all():
        raise ValueError("Invalid source scores")
    groups = _groups(labels, classes)
    means = np.stack([scores[group].mean(0) for group in groups])
    values = _aggregate(means, [len(group) for group in groups])
    return dict(zip(METRICS, map(float, values)))


def validation_score(predictions, labels, classes):
    metrics = metrics_from_scores(source_scores(predictions), labels, classes)
    return (metrics["original_macro_accuracy"] + metrics["background_macro_accuracy"]) / 2


def bootstrap_scores(scores, labels, classes, samples, confidence, seed):
    """One draw selects a source, retaining all its background views and seed means."""
    scores = np.asarray(scores, dtype=np.float64)
    groups = _groups(labels, classes)
    rng = np.random.default_rng(seed)
    draws = np.empty((samples, len(METRICS)))
    counts = [len(group) for group in groups]
    for index in range(samples):
        means = np.stack([scores[rng.choice(group, size=len(group), replace=True)].mean(0) for group in groups])
        draws[index] = _aggregate(means, counts)
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(draws, [alpha, 1 - alpha], axis=0)
    return {name: {"lower": float(lo), "upper": float(hi)} for name, lo, hi in zip(METRICS, lower, upper)}


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


PREDICTION_FIELDS = ("seed", "split", "method", "source_id", "class_id", "view", "condition", "pair_id",
                     "donor_id", "prediction", "correct", "true_probability", "confidence", "nll", "eligible_foreground")
SOURCE_FIELDS = ("seed", "split", "method", "source_id", "class_id", "original_accuracy",
                 "background_accuracy", "accuracy_drop", "prediction_flip_rate")


def prediction_rows(seed, split, method, cache, indices, labels, prediction):
    for local, source_index in enumerate(indices):
        source = cache["sources"][source_index]
        for view in range(prediction["prediction"].shape[1]):
            yield {"seed": seed, "split": split, "method": method, "source_id": source["source_id"],
                   "class_id": int(labels[local]), "view": view, "condition": "original" if view == 0 else "background",
                   "pair_id": "" if view == 0 else (view - 1) // 2,
                   "donor_id": "" if view == 0 else cache["plan"][source_index][view - 1],
                   "prediction": int(prediction["prediction"][local, view]),
                   "correct": int(prediction["correct"][local, view]),
                   **{key: format(float(prediction[key][local, view]), ".8g")
                      for key in ("true_probability", "confidence", "nll")},
                   "eligible_foreground": int(cache["eligible"][source_index])}


def source_rows(seed, split, method, sources, indices, labels, scores):
    for index, source_index in enumerate(indices):
        yield {"seed": seed, "split": split, "method": method,
               "source_id": sources[source_index]["source_id"], "class_id": int(labels[index]),
               **dict(zip(METRICS[:4], map(float, scores[index])))}


def eligibility_rows(sources, cache):
    for index, source in enumerate(sources):
        yield {"source_id": source["source_id"], "class_id": source["class_id"], "class_name": source["class_name"],
               "eligible": int(cache["eligible"][index]), "patch_count": int(cache["patch_counts"][index]),
               "foreground_pixels": int(cache["foreground_pixels"][index])}

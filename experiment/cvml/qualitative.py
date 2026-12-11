"""Exact model-input illustrations and labels from cached-test predictions."""
import html
from pathlib import Path

import numpy as np
from PIL import Image

from .common import digest_file, resolve_path, write_json
from .evaluation import write_csv
from .experiment import METHODS
from .views import BackgroundViews, data_path


class QualitativeInputError(ValueError):
    pass


def select_examples(cache, predictions, per_class, disagreements):
    eligible = np.flatnonzero(cache["eligible"])
    ordered = sorted(eligible.tolist(), key=lambda index: cache["sources"][index]["source_id"])
    selected, counts = [], {}
    for index in ordered:
        label = cache["sources"][index]["class_id"]
        if counts.get(label, 0) < per_class:
            selected.append({"index": index, "reason": "class_coverage_source_id_order", "views": [0, 1, 2]})
            counts[label] = counts.get(label, 0) + 1
    if not disagreements:
        return selected
    covariance, augmentation = predictions["fg_covariance"], predictions["fg_augmentation"]
    if not np.array_equal(covariance["indices"], augmentation["indices"]):
        raise ValueError("Qualitative comparisons require the same foreground sources")
    good = covariance["prediction"]["correct"][:, 1:]
    base = augmentation["prediction"]["correct"][:, 1:]
    used = {row["index"] for row in selected}
    local_order = sorted(range(len(covariance["indices"])),
                         key=lambda local: cache["sources"][covariance["indices"][local]]["source_id"])
    for condition, reason in ((good & ~base, "posthoc_covariance_correct_augmentation_wrong"),
                              (~good & base, "posthoc_covariance_wrong_augmentation_correct")):
        added = 0
        for local in local_order:
            index = int(covariance["indices"][local])
            if index in used or not condition[local].any():
                continue
            view = int(np.flatnonzero(condition[local])[0]) + 1
            paired = ((view - 1) ^ 1) + 1
            selected.append({"index": index, "reason": reason, "views": [0, *sorted((view, paired))]})
            used.add(index)
            added += 1
            if added >= disagreements:
                break
    return selected


class QualitativeWriter:
    def __init__(self, config, run, reference, per_class, disagreements):
        self.root = run.path / "results/qualitative"
        self.config, self.reference = config, reference
        self.per_class, self.disagreements = per_class, disagreements
        self.examples, self.predictions, self.assets, self.errors = [], [], [], []
        self.classes = reference["classes"]

    def _verify(self, root, relative, expected):
        path = data_path(root, relative)
        if digest_file(path) != expected:
            raise QualitativeInputError("Raw illustration input checksum differs from the cached-feature manifest")

    def collect(self, seed, cache, predictions, lock):
        size = self.reference["settings"]["image_size"]
        pet_root = resolve_path(self.config["data"]["pet_root"])
        dtd_root = resolve_path(self.config["data"]["dtd_root"])
        donors = self.reference["donors"]["test"]
        donor_lookup = {row["donor_id"]: row for row in donors}
        dataset = BackgroundViews(cache["sources"], donors, cache["plan"], pet_root, dtd_root, size)
        lookup = {method: {int(index): local for local, index in enumerate(record["indices"])}
                  for method, record in predictions.items()}
        for selection in select_examples(cache, predictions, self.per_class, self.disagreements):
            index, views = selection["index"], selection["views"]
            source = cache["sources"][index]
            source_id = source["source_id"]
            if Path(source_id).name != source_id or source_id in (".", "..") or "\\" in source_id:
                raise ValueError("Unsafe qualitative source ID")
            try:
                self._verify(pet_root, source["image"], source["image_sha256"])
                self._verify(pet_root, source["trimap"], source["trimap_sha256"])
                for view in views[1:]:
                    donor = donor_lookup[cache["plan"][index][view - 1]]
                    self._verify(dtd_root, donor["image"], donor["image_sha256"])
                original, mask, _, patches, area = dataset.source(index)
                if patches != int(cache["patch_counts"][index]) or area != int(cache["foreground_pixels"][index]):
                    raise QualitativeInputError("Qualitative trimap eligibility differs from the feature cache")
                images = {view: dataset[index * dataset.views + view]["image"] for view in views}
                if any(not np.array_equal(image[:, mask != 2], original[:, mask != 2]) for image in images.values()):
                    raise QualitativeInputError("Foreground/border pixels changed in an illustration")
            except (OSError, ValueError) as error:
                self.errors.append({"seed": seed, "source_id": source_id, "reason": str(error),
                                    "sampling_reason": selection["reason"]})
                continue
            directory = self.root / f"seed_{seed}" / source_id
            directory.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8)).save(directory / "trimap.png")
            palette = np.array([[0, 0, 0], [66, 184, 104], [38, 68, 96], [255, 196, 64]], dtype=np.uint8)
            Image.fromarray(palette[mask]).save(directory / "trimap_color.png")
            example_predictions, assets = [], []
            for view, image in images.items():
                name = "original_input.png" if view == 0 else f"background_view_{view:02d}.png"
                path = directory / name
                Image.fromarray(image.transpose(1, 2, 0)).save(path)
                donor_id = "" if view == 0 else cache["plan"][index][view - 1]
                asset = {"seed": seed, "source_id": source_id, "class_id": source["class_id"],
                         "class_name": self.classes[str(source["class_id"])], "view": view, "donor_id": donor_id,
                         "image": path.relative_to(self.root).as_posix(),
                         "trimap": (directory / "trimap.png").relative_to(self.root).as_posix(),
                         "trimap_color": (directory / "trimap_color.png").relative_to(self.root).as_posix(),
                         "sampling_reason": selection["reason"], "image_sha256": digest_file(path)}
                assets.append(asset)
                for method in METHODS:
                    record = predictions[method]
                    local = lookup[method][index]
                    if int(record["labels"][local]) != source["class_id"]:
                        raise ValueError("Qualitative target differs from cached-test labels")
                    predicted = int(record["prediction"]["prediction"][local, view])
                    example_predictions.append({"seed": seed, "source_id": source_id, "view": view,
                        "method": method, "class_id": source["class_id"], "class_name": asset["class_name"],
                        "prediction": predicted, "prediction_name": self.classes[str(predicted)],
                        "correct": int(record["prediction"]["correct"][local, view]),
                        "confidence": float(record["prediction"]["confidence"][local, view]),
                        "true_probability": float(record["prediction"]["true_probability"][local, view]),
                        "nll": float(record["prediction"]["nll"][local, view]), "donor_id": donor_id,
                        "image": asset["image"], "head_sha256": lock["seeds"][str(seed)][method]["selected_head_sha256"],
                        "sampling_reason": selection["reason"]})
            example = {"seed": seed, "source_id": source_id, "class_id": source["class_id"],
                       "class_name": self.classes[str(source["class_id"])], "sampling_reason": selection["reason"],
                       "image_size": size, "source_image": source["image"], "source_image_sha256": source["image_sha256"],
                       "source_trimap": source["trimap"], "source_trimap_sha256": source["trimap_sha256"],
                       "feature_cache_key": cache["key"], "views": assets,
                       "predictions": example_predictions, "head_budget": lock["final_iteration_limit"],
                       "convergence_status": "unresolved_user_accepted" if lock.get("authorization") else "stability_policy_passed"}
            write_json(directory / "example.json", example)
            write_csv(directory / "predictions.csv", example_predictions, list(example_predictions[0]))
            self.examples.append(example)
            self.predictions.extend(example_predictions)
            self.assets.extend(assets)

    def finalize(self):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.predictions:
            write_csv(self.root / "predictions.csv", self.predictions, list(self.predictions[0]))
            write_csv(self.root / "examples.csv", self.assets, list(self.assets[0]))
        report = {"status": "complete" if not self.errors else "partial", "examples": len(self.examples),
                  "image_views": len(self.assets), "prediction_rows": len(self.predictions), "errors": self.errors,
                  "per_class_per_seed": self.per_class, "disagreement_examples_per_direction_per_seed": self.disagreements,
                  "sampling": "common foreground sources; source-ID-ordered class coverage plus separately labelled posthoc covariance/augmentation successes and regressions",
                  "interpretation": "Illustrations only; posthoc disagreement examples are not a performance estimate and do not select or change any head.",
                  "image_resolution": self.reference["settings"]["image_size"],
                  "mask_labels": {"1": "foreground", "2": "background", "3": "uncertain preserved border"},
                  "convergence_statuses": sorted({row["convergence_status"] for row in self.examples}),
                  "gallery": "results/qualitative/gallery.html"}
        write_json(self.root / "manifest.json", report)
        escape = html.escape
        sections = []
        for example in self.examples:
            images = []
            for asset in example["views"]:
                caption = "원본 입력" if asset["view"] == 0 else f"배경 교체 view {asset['view']}: {asset['donor_id']}"
                images.append(f'<figure><img loading="lazy" src="{escape(asset["image"], quote=True)}"><figcaption>{escape(caption)}</figcaption></figure>')
            mask_path = example["views"][0]["trimap_color"]
            images.append(f'<figure><img loading="lazy" src="{escape(mask_path, quote=True)}"><figcaption>마스크: 전경=초록, 배경=파랑, 보존 경계=노랑</figcaption></figure>')
            records = {(row["method"], row["view"]): row for row in example["predictions"]}
            table = []
            for method in METHODS:
                cells = []
                for asset in example["views"]:
                    row = records[(method, asset["view"])]
                    color = "correct" if row["correct"] else "incorrect"
                    label = escape(row["prediction_name"]) + f' ({row["confidence"]:.1%})'
                    cells.append(f'<td class="{color}">{label}</td>')
                table.append('<tr><th>' + escape(method) + '</th>' + ''.join(cells) + '</tr>')
            headers = ''.join(f'<th>{"원본" if asset["view"] == 0 else "배경 view " + str(asset["view"])}</th>' for asset in example["views"])
            sections.append(f'<section><h2>{escape(example["source_id"])} · 정답: {escape(example["class_name"])} · seed {example["seed"]}</h2>'
                            f'<p>표본 선택: {escape(example["sampling_reason"])}</p><div class="images">{"".join(images)}</div>'
                            f'<table><thead><tr><th>방법</th>{headers}</tr></thead><tbody>{"".join(table)}</tbody></table></section>')
        document = ('<!doctype html><html lang="ko"><meta charset="utf-8"><title>고정 head 정성 분석</title>'
                    '<style>body{font-family:system-ui;margin:24px;color:#17202a}section{border-top:1px solid #bbb;padding:20px 0}'
                    '.images{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;max-width:240px}img{width:224px;height:224px}'
                    'figcaption{font-size:12px;overflow-wrap:anywhere}table{border-collapse:collapse;margin-top:12px}'
                    'td,th{border:1px solid #bbb;padding:6px;text-align:left}.correct{background:#e8f7eb}.incorrect{background:#fdecee}</style>'
                    '<h1>고정 head의 test 정성 분석</h1><p>수렴 기준 미달을 수용한 평가는 수렴 완료를 뜻하지 않습니다. '
                    '추가 학습 없이 잠근 head의 예측이며, 수렴 상태는 각 example.json에 기록됩니다.</p>'
                    '<p>이미지는 실제 모델 해상도의 입력과 원시 trimap에서 재구성했습니다. '
                    '녹색 셀은 정답, 붉은 셀은 오답입니다. 수렴 상태와 표본 선택 사유는 각 example.json에 보존됩니다.</p>'
                    '<p>품종별 고정 표본과 사후 선택한 양방향 불일치 사례를 포함합니다. 전체 성능은 '
                    '<a href="../final_test/metrics.csv">전체 test 지표</a>에서 확인하세요.</p>' + ''.join(sections) + '</html>')
        (self.root / "gallery.html").write_text(document, encoding="utf-8")
        return report

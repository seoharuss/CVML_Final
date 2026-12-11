"""Scientific invariants on tiny CPU fixtures, never the real Pet/DTD test set."""
import csv
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from cvml.classifier import background_covariance, fit_head, predict_head, rotate_covariance
from cvml.common import ROOT, digest_file, load_config
from cvml.evaluation import bootstrap_scores, source_scores
from cvml.experiment import execute_experiment
from cvml.experiment_config import experiment_settings
from cvml.features import extract_features
from cvml.results import export_runs
from cvml.tracking import Run
from cvml.views import compose_background, foreground_weights, make_donor_plan


class TinyDino(torch.nn.Module):
    def __init__(self, fail_after=None):
        super().__init__()
        self.calls, self.fail_after = 0, fail_after
        self.eval()

    def forward_features(self, x):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("fixture interruption")
        patches = x.unfold(2, 14, 14).unfold(3, 14, 14).mean((-1, -2)).flatten(2).transpose(1, 2)
        contextual = patches + 0.25 * patches.mean(1, keepdim=True)
        tokens = torch.cat((contextual, patches.square().mean(-1, keepdim=True)), dim=-1)
        return {"x_norm_clstoken": tokens.mean(1), "x_norm_patchtokens": tokens}


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = load_config("configs/server.json")
        self.config["paths"] = {name: str(self.root / name) for name in ("data", "cache", "runs", "exports")}
        self.config["data"].update(pet_root=str(self.root / "pet"), dtd_root=str(self.root / "dtd"))
        self.config["experiment"].update(image_size=28, background_pairs=1, seeds=[11, 12], batch_size=4,
            num_workers=0, cpu_threads=1, feature_checkpoint_batches=1, head_norms=[2.0], lambdas=[0.0, 0.5],
            head_max_iter=25, head_history_size=5, bootstrap_samples=20)
        self.settings = experiment_settings(self.config)

    def dataset(self):
        sources, donors = {}, {}
        for split in ("train", "val", "test"):
            sources[split], donors[split] = [], []
            for label in range(2):
                for index in range(3 if split == "train" else 2):
                    source_id = f"{split}_breed{label}_{index}"
                    image_rel = f"images/{source_id}.jpg"
                    mask_rel = f"annotations/trimaps/{source_id}.png"
                    image_path = self.root / "pet" / image_rel
                    mask_path = self.root / "pet" / mask_rel
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    image = np.full((28, 28, 3), 110, dtype=np.uint8)
                    image[:14, :14] = [220, 20, 20] if label == 0 else [20, 20, 220]
                    mask = np.full((28, 28), 2, dtype=np.uint8)
                    mask[:14, :14], mask[:14, 14:] = 1, 3
                    if (split == "train" and label == 0 and index == 0) or (split == "test" and label == 1 and index == 1):
                        mask[:] = 2
                    Image.fromarray(image).save(image_path)
                    Image.fromarray(mask).save(mask_path)
                    sources[split].append({"source_id": source_id, "class_id": label, "class_name": f"breed{label}",
                        "split": split, "image": image_rel, "trimap": mask_rel,
                        "image_sha256": digest_file(image_path), "trimap_sha256": digest_file(mask_path)})
                donor_id = f"texture{label}/{split}.jpg"
                relative = "images/" + donor_id
                path = self.root / "dtd" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (35, 21), (20, 210, 40) if label == 0 else (190, 150, 60)).save(path)
                donors[split].append({"donor_id": donor_id, "split": split, "image": relative,
                                      "image_sha256": digest_file(path)})
        return sources, donors

    def extract(self, sources, donors, model, split="train", seed=11):
        return extract_features(self.config, self.settings, model, "cpu", sources[split], donors[split], split,
                                seed, "fixture-manifest", "fixture-weights", feature_dim=4)

    def test_only_background_changes_and_patch_blocks_are_strict(self):
        mask = np.full((28, 28), 2, dtype=np.uint8)
        mask[:14, :14] = 1
        mask[:14, 14:] = 3
        mask[14:, :14] = 1
        mask[14, 0] = 2  # One background pixel rejects this whole patch.
        weights, patches, area = foreground_weights(mask)
        np.testing.assert_array_equal(weights, [1, 0, 0, 0])
        self.assertEqual((patches, area), (1, 196))
        original = np.full((3, 28, 28), 10, dtype=np.uint8)
        donor = np.full_like(original, 200)
        composed = compose_background(original, donor, mask)
        np.testing.assert_array_equal(composed[:, mask != 2], original[:, mask != 2])
        np.testing.assert_array_equal(composed[:, mask == 2], donor[:, mask == 2])

    def test_donor_pairs_keep_repeats_and_reject_split_leakage(self):
        sources = [{"source_id": "a", "split": "train"}, {"source_id": "b", "split": "train"}]
        donors = [{"donor_id": "texture/x.jpg", "split": "train"}]
        first = make_donor_plan(sources, donors, 4, 11, "train")
        self.assertEqual(first, [["texture/x.jpg"] * 8] * 2)
        self.assertEqual(first, make_donor_plan(sources, donors, 4, 11, "train"))
        with self.assertRaises(ValueError):
            make_donor_plan(sources, [{"donor_id": "other/x.jpg", "split": "test"}], 4, 11, "train")

    def test_covariance_formula_and_rotation_null_cases(self):
        features = np.array([[[0, 0], [3, 0], [1, 0], [4, 1], [1, 1]],
                             [[0, 0], [3, 0], [1, 0], [4, 1], [1, 1]]], dtype=float)
        # Differences have a nonzero mean: np.cov would incorrectly erase this signal.
        np.testing.assert_allclose(background_covariance(features), np.diag([3.25, 0]))
        matrix = np.diag([0.1, 1, 2, 4])
        rotated, q, report = rotate_covariance(matrix, 19)
        np.testing.assert_allclose(np.linalg.eigvalsh(rotated), np.linalg.eigvalsh(matrix))
        np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(q), 1)
        for matrix in (np.zeros((4, 4)), np.eye(4)):
            rotated, _, report = rotate_covariance(matrix, 19)
            np.testing.assert_allclose(rotated, matrix, atol=1e-12)
            self.assertTrue(report["isotropic"])

    def test_norm_centering_and_lambda_zero_equivalence(self):
        rng = np.random.default_rng(2)
        labels = np.repeat([0, 1], 8)
        features = rng.normal(scale=0.05, size=(16, 3, 4))
        features[labels == 0, :, 0] += 1
        features[labels == 1, :, 0] -= 1
        first = fit_head(features, labels, 2, 2.0, 0, None, 3, self.settings)
        second = fit_head(features, labels, 2, 2.0, 0, np.diag([100, 3, 2, 1]), 3, self.settings)
        np.testing.assert_allclose(first["weight"], second["weight"], atol=1e-10)
        np.testing.assert_allclose(first["weight"].mean(0), 0, atol=1e-10)
        self.assertAlmostEqual(np.linalg.norm(first["weight"]), 2)
        self.assertGreater(predict_head(first, features, labels)["correct"].mean(), 0.95)

    def test_feature_resume_and_completed_cache_corruption_detection(self):
        sources, donors = self.dataset()
        with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
            self.extract(sources, donors, TinyDino(fail_after=1))
        metadata_path = next((self.root / "cache/features").glob("*/metadata.json"))
        self.assertEqual(json.loads(metadata_path.read_text())["completed_views"], 4)
        resumed = self.extract(sources, donors, TinyDino())
        reused = self.extract(sources, donors, TinyDino(fail_after=0))
        self.assertTrue(reused["reused"])
        np.testing.assert_array_equal(resumed["features"], reused["features"])
        path = Path(resumed["path"]) / "features.npy"
        values = np.load(path, mmap_mode="r+")
        values[0, 0, 0, 0] += 1
        values.flush()
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.extract(sources, donors, TinyDino())

    def test_bootstrap_groups_views_by_source(self):
        predicted = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        labels = np.array([0, 0, 1, 1])
        original = {"prediction": predicted, "correct": predicted == labels[:, None]}
        repeated = {key: np.c_[value[:, :1], np.repeat(value[:, 1:], 100, axis=1)] for key, value in original.items()}
        first, second = source_scores(original), source_scores(repeated)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(bootstrap_scores(first, labels, 2, 50, 0.95, 1),
                         bootstrap_scores(second, labels, 2, 50, 0.95, 1))
        zero = bootstrap_scores(first - second, labels, 2, 50, 0.95, 1)
        self.assertTrue(all(ci == {"lower": 0.0, "upper": 0.0} for ci in zero.values()))

    def test_spawn_workers_match_sequential_features(self):
        sources, donors = self.dataset()
        sequential = self.extract(sources, donors, TinyDino())
        self.config["paths"]["cache"] = str(self.root / "parallel_cache")
        self.settings["num_workers"] = 2
        parallel = self.extract(sources, donors, TinyDino())
        self.assertEqual(sequential["key"], parallel["key"])
        np.testing.assert_allclose(sequential["features"], parallel["features"], atol=1e-7)

    def test_all_seeds_lock_before_test_and_cache_reuse_reproduces_results(self):
        sources, donors = self.dataset()
        run = Run(self.config["paths"]["runs"], "run-experiment", self.config, ["CPU fixture"])
        seen_test = []
        original = extract_features

        def checked(*args, **kwargs):
            if args[6] == "test":
                lock = json.loads((run.path / "artifacts/selection_lock.json").read_text())
                self.assertEqual(set(lock["seeds"]), {"11", "12"})
                for methods in lock["seeds"].values():
                    self.assertEqual(len(methods), 6)
                    radii = [methods[name]["radius"] for name in ("fg_augmentation", "fg_covariance", "fg_rotated")]
                    self.assertEqual(len(set(radii)), 1)
                seen_test.append(args[7])
            return original(*args, **kwargs)

        with run.capture(), mock.patch("cvml.experiment.extract_features", side_effect=checked):
            summary = execute_experiment(self.config, run, "cpu", self.settings, sources, donors,
                                         {"0": "breed0", "1": "breed1"}, "fixture-manifest", TinyDino(), "fixture-weights", 4)
        self.assertEqual(seen_test, [11, 12])
        self.assertTrue(summary["complete"] and summary["test_evaluated"])
        self.assertEqual(summary["aggregate"]["test"]["cls_original"]["sources"], 4)
        self.assertEqual(summary["aggregate"]["test"]["fg_covariance"]["sources"], 3)
        self.assertTrue((run.path / "results/seed_11/test/predictions.csv").is_file())
        with (run.path / "artifacts/eligibility_counts_test.csv").open() as stream:
            counts = list(csv.DictReader(stream))
        self.assertEqual([int(row["excluded_sources"]) for row in counts], [0, 1])
        bundle = export_runs(self.config, [run.id])
        self.assertTrue(bundle.name.startswith("experiment_"))
        with tarfile.open(bundle) as archive:
            names = archive.getnames()
            self.assertTrue(any(name.endswith("heads/fg_covariance.npz") for name in names))
            self.assertTrue(any(name.endswith("artifacts/selection_lock.json") for name in names))
            self.assertFalse(any("features.npy" in name or "tokens/" in name for name in names))
        second = Run(self.config["paths"]["runs"], "run-experiment", self.config, ["CPU resumed fixture"])
        with second.capture():
            repeated = execute_experiment(self.config, second, "cpu", self.settings, sources, donors,
                                          {"0": "breed0", "1": "breed1"}, "fixture-manifest", TinyDino(fail_after=0), "fixture-weights", 4)
        self.assertEqual(summary["aggregate"], repeated["aggregate"])

    def test_pilot_never_extracts_test(self):
        sources, donors = self.dataset()
        settings = experiment_settings(self.config, pilot=True)
        run = Run(self.config["paths"]["runs"], "run-experiment", self.config, ["CPU pilot fixture"])
        original = extract_features

        def checked(*args, **kwargs):
            self.assertNotEqual(args[6], "test")
            return original(*args, **kwargs)

        with run.capture(), mock.patch("cvml.experiment.extract_features", side_effect=checked):
            summary = execute_experiment(self.config, run, "cpu", settings, sources, donors,
                                         {"0": "breed0", "1": "breed1"}, "fixture-pilot", TinyDino(), "fixture-weights", 4)
        self.assertFalse(summary["test_evaluated"])
        self.assertNotIn("test", summary["aggregate"])

    def test_slurm_modes_environment_and_failure_export_without_submission(self):
        script = (ROOT / "slurm_script/submit.sh").read_text()
        conda_base = self.root / "fake conda"
        profile = conda_base / "etc/profile.d/conda.sh"
        profile.parent.mkdir(parents=True)
        profile.write_text('conda() { export CONDA_PREFIX="$2"; export PATH="$STUB_BIN:$PATH"; }\n')
        binaries = self.root / "fake bin"
        binaries.mkdir()
        python = binaries / "python"
        python.write_text('#!/bin/bash\nprintf "%s|%s\\n" "$CONDA_PREFIX" "$*" >> "$CALL_LOG"\n'
                          'if [[ "${4:-}" == "${FAIL_STAGE:-none}" ]]; then exit 7; fi\n')
        python.chmod(0o700)
        config = self.root / "test config.json"
        config.write_text("{}")
        env = {**os.environ, "SLURM_JOB_ID": "fixture-only", "STUB_BIN": str(binaries)}
        env.pop("FAIL_STAGE", None)
        for mode, expected in (("full", ["setup", "doctor", "run-experiment", "export"]),
                               ("pilot", ["setup", "doctor", "run-experiment", "export"]),
                               ("prepare", ["setup", "doctor", "prepare-data", "prepare-model", "smoke-model", "export"])):
            with self.subTest(mode=mode):
                text = script.replace('EXPERIMENT_DIR="' + str(ROOT) + '"', 'EXPERIMENT_DIR="' + str(self.root) + '"')
                text = text.replace('CONDA_BASE="/home/nas_main/youngwoo/.miniconda3"', 'CONDA_BASE="' + str(conda_base) + '"')
                text = text.replace('EXPERIMENT_MODE="full"', 'EXPERIMENT_MODE="' + mode + '"')
                target = self.root / (mode + ".sh")
                target.write_text(text)
                log = self.root / (mode + ".calls")
                result = subprocess.run(["bash", str(target), str(config)],
                    env={**env, "CALL_LOG": str(log)}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                calls = log.read_text().splitlines()
                stages = [line.split(str(config) + " ", 1)[1].split()[0] for line in calls]
                self.assertEqual(stages, expected)
                self.assertTrue(all(line.startswith(str(conda_base / "envs/r-self2") + "|") for line in calls))
                if mode in ("full", "pilot"):
                    self.assertEqual("--pilot" in calls[2], mode == "pilot")
        log = self.root / "failure.calls"
        result = subprocess.run(["bash", str(self.root / "full.sh"), str(config)],
            env={**env, "CALL_LOG": str(log), "FAIL_STAGE": "run-experiment"}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 7)
        self.assertTrue(log.read_text().splitlines()[-1].endswith("export --all"))
        log = self.root / "no-job.calls"
        no_job = {**env, "CALL_LOG": str(log)}
        no_job.pop("SLURM_JOB_ID")
        result = subprocess.run(["bash", str(self.root / "full.sh"), str(config)],
            env=no_job, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()

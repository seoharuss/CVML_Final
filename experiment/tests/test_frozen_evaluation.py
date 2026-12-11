"""Explicit acceptance permits evaluation, never retraining or falsifying convergence."""
import csv
import json
import os
import subprocess
import tarfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

import test_convergence as fixtures
import cvml.convergence as convergence
from cvml.common import ROOT, digest_file, write_json
from cvml.finalization import DEFAULT_POLICY, load_locked_test_cache, stability_decision
from cvml.frozen_evaluation import execute_frozen_evaluation, prepare_frozen_source
from cvml.qualitative import select_examples
from cvml.results import export_runs
from cvml.tracking import Run
from cvml.views import BackgroundViews


class FrozenEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.fixture = fixtures.ConvergenceTest(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.config = self.fixture.root, self.fixture.config
        reference = self.fixture.reference()
        self.source_run = Run(self.config["paths"]["runs"], "check-convergence", self.config, ["CPU source fixture"])

        def blocked(*args, **kwargs):
            decision = stability_decision(*args, **kwargs)
            decision["eligible"] = False
            decision["checks"][0].update(eligible=False, reasons="fixture_unresolved_convergence")
            return decision

        with self.source_run.capture(), mock.patch("cvml.finalization.stability_decision", side_effect=blocked):
            convergence.execute_convergence(self.config, self.source_run, "cpu", reference,
                                            finalization_policy=DEFAULT_POLICY)

    def source(self):
        return prepare_frozen_source(self.config, self.source_run.id, 60, True)

    def test_unresolved_source_requires_explicit_acceptance_and_preserves_decision(self):
        path = self.source_run.path / "artifacts/finalization_decision.json"
        before = digest_file(path)
        with self.assertRaises(PermissionError):
            prepare_frozen_source(self.config, self.source_run.id, 60, False)
        source = self.source()
        self.assertTrue(source["accepted_unresolved"])
        self.assertFalse(source["decision"]["eligible"])
        self.assertEqual(len(source["heads"]), 12)
        self.assertEqual(digest_file(path), before)

    def test_saved_heads_only_exact_images_and_job_scoped_export(self):
        source = self.source()
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "frozen-fixture-job"}):
            run = Run(self.config["paths"]["runs"], "evaluate-frozen", self.config, ["CPU frozen evaluation fixture"])
        seen = []
        original_loader = convergence._load_recorded_cache

        def checked(config, reference, seed, split):
            self.assertEqual(split, "test")  # Evaluation must not read train/val feature arrays.
            lock = json.loads((run.path / "artifacts/final_selection_lock.json").read_text())
            acceptance = json.loads((run.path / "artifacts/convergence_acceptance.json").read_text())
            self.assertEqual(set(lock["seeds"]), {"11", "12"})
            self.assertTrue(all(len(methods) == 6 for methods in lock["seeds"].values()))
            self.assertTrue(acceptance["accepted_unresolved_convergence"])
            self.assertFalse(json.loads((run.path / "artifacts/finalization_decision.json").read_text())["eligible"])
            seen.append(seed)
            return original_loader(config, reference, seed, split)

        with run.capture(), mock.patch("cvml.classifier.fit_head", side_effect=AssertionError("no fitting")), \
                mock.patch("cvml.experiment.fit_head", side_effect=AssertionError("no fitting")), \
                mock.patch("cvml.convergence._fit_candidates", side_effect=AssertionError("no selection")), \
                mock.patch("cvml.features.extract_features", side_effect=AssertionError("no extraction")), \
                mock.patch("cvml.model.load_frozen_model", side_effect=AssertionError("no backbone")), \
                mock.patch("cvml.convergence._load_recorded_cache", side_effect=checked):
            summary = execute_frozen_evaluation(self.config, run, "cpu", source, 1, 1)
        self.assertEqual(seen, [11, 12])
        self.assertTrue(summary["complete"] and summary["test_evaluated"])
        self.assertFalse(summary["training_performed"] or summary["features_extracted"] or summary["convergence_verified"])
        self.assertEqual(summary["copied_saved_heads"], 12)
        self.assertEqual(summary["qualitative"]["status"], "complete")
        self.assertGreaterEqual(summary["qualitative"]["examples"], 4)
        for entry in source["heads"].values():
            self.assertEqual(digest_file(run.path / entry["relative"]), entry["sha256"])
        qualitative = run.path / "results/qualitative"
        example_path = next(qualitative.glob("seed_11/*/example.json"))
        example = json.loads(example_path.read_text())
        reference = source["reference"]
        cache = original_loader(self.config, reference, 11, "test")
        dataset = BackgroundViews(cache["sources"], reference["donors"]["test"], cache["plan"],
            Path(self.config["data"]["pet_root"]), Path(self.config["data"]["dtd_root"]), 28)
        index = next(index for index, row in enumerate(cache["sources"]) if row["source_id"] == example["source_id"])
        original, mask, _, _, _ = dataset.source(index)
        for asset in example["views"]:
            with Image.open(qualitative / asset["image"]) as image:
                pixels = np.asarray(image).transpose(2, 0, 1)
            expected = dataset[index * dataset.views + asset["view"]]["image"]
            np.testing.assert_array_equal(pixels, expected)
            np.testing.assert_array_equal(pixels[:, mask != 2], original[:, mask != 2])
        with Image.open(qualitative / example["views"][0]["trimap"]) as image:
            np.testing.assert_array_equal(np.asarray(image), mask)
        self.assertTrue((qualitative / "gallery.html").is_file())
        with (run.path / "results/final_test/seed_11/test/predictions.csv").open() as stream:
            actual = {(row["source_id"], row["method"], int(row["view"])): int(row["prediction"])
                      for row in csv.DictReader(stream)}
        self.assertTrue(all(actual[(row["source_id"], row["method"], row["view"])] == row["prediction"]
                            for row in example["predictions"]))
        bundle = export_runs(self.config, job_id="frozen-fixture-job")
        with tarfile.open(bundle) as archive:
            manifest = json.load(archive.extractfile("export_manifest.json"))
            self.assertEqual(manifest["run_ids"], [run.id])
            self.assertTrue(any(name.endswith("results/qualitative/gallery.html") for name in archive.getnames()))
        self.assertTrue(bundle.name.startswith("final_evaluation_"))
        acceptance_path = run.path / "artifacts/convergence_acceptance.json"
        acceptance = json.loads(acceptance_path.read_text())
        acceptance["head_budget"] = 61
        write_json(acceptance_path, acceptance)
        with self.assertRaisesRegex(ValueError, "acceptance"), \
                mock.patch("cvml.convergence._load_recorded_cache", side_effect=AssertionError("test must not open")):
            load_locked_test_cache(self.config, run, reference, 11, summary["final_selection_lock_sha256"])

    def test_changed_raw_image_is_reported_without_faking_an_illustration(self):
        source = self.source()
        selected = next(row for row in source["reference"]["sources"]["test"] if row["class_id"] == 0)
        path = Path(self.config["data"]["pet_root"]) / selected["image"]
        Image.new("RGB", (28, 28), (0, 255, 0)).save(path)
        run = Run(self.config["paths"]["runs"], "evaluate-frozen", self.config, ["CPU partial illustration fixture"])
        with run.capture():
            summary = execute_frozen_evaluation(self.config, run, "cpu", source, 1, 0)
        self.assertTrue(summary["test_evaluated"])
        self.assertEqual(summary["qualitative"]["status"], "partial")
        self.assertEqual({row["source_id"] for row in summary["qualitative"]["errors"]}, {selected["source_id"]})
        self.assertFalse((run.path / f"results/qualitative/seed_11/{selected['source_id']}/original_input.png").exists())

    def test_slurm_script_evaluates_only_and_exports_its_job(self):
        script = (ROOT / "slurm_script/submit_final_evaluation.sh").read_text()
        conda = self.root / "fake conda"
        profile = conda / "etc/profile.d/conda.sh"
        profile.parent.mkdir(parents=True)
        profile.write_text('conda() { export CONDA_PREFIX="$2"; export PATH="$STUB_BIN:$PATH"; }\n')
        binaries = self.root / "fake bin"
        binaries.mkdir()
        python = binaries / "python"
        python.write_text('#!/bin/bash\nprintf "%s|%s\\n" "$CONDA_PREFIX" "$*" >> "$CALL_LOG"\n'
                          'if [[ "${4:-}" == "${FAIL_STAGE:-none}" ]]; then exit 7; fi\n')
        python.chmod(0o700)
        target = self.root / "final.sh"
        target.write_text(script.replace('EXPERIMENT_DIR="' + str(ROOT) + '"', 'EXPERIMENT_DIR="' + str(self.root) + '"')
            .replace('CONDA_BASE="/home/nas_main/youngwoo/.miniconda3"', 'CONDA_BASE="' + str(conda) + '"'))
        config = self.root / "test config.json"
        config.write_text("{}")
        for failure in ("none", "evaluate-frozen"):
            log = self.root / (failure + ".calls")
            env = {**os.environ, "SLURM_JOB_ID": "fixture-only", "STUB_BIN": str(binaries),
                   "CALL_LOG": str(log), "FAIL_STAGE": failure}
            result = subprocess.run(["bash", str(target), str(config)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0 if failure == "none" else 7, result.stderr)
            calls = log.read_text().splitlines()
            self.assertEqual([line.split(str(config) + " ", 1)[1].split()[0] for line in calls],
                             ["setup", "doctor", "evaluate-frozen", "export"])
            self.assertIn("--head-budget 4000", calls[2])
            self.assertIn("--accept-unresolved-convergence", calls[2])
            self.assertTrue(calls[-1].endswith("export --job-id fixture-only"))


class QualitativeSelectionTest(unittest.TestCase):
    def test_disagreements_include_both_directions_and_keep_background_pairs(self):
        cache = {"eligible": np.ones(3, dtype=bool), "sources": [
            {"source_id": name, "class_id": 0} for name in ("a", "b", "c")]}
        predictions = {
            "fg_covariance": {"indices": np.arange(3), "prediction": {"correct": np.array([[1, 1, 1], [1, 0, 0], [1, 1, 1]], dtype=bool)}},
            "fg_augmentation": {"indices": np.arange(3), "prediction": {"correct": np.array([[1, 0, 0], [1, 1, 1], [1, 1, 1]], dtype=bool)}}}
        examples = select_examples(cache, predictions, 0, 1)
        self.assertEqual({row["reason"] for row in examples}, {
            "posthoc_covariance_correct_augmentation_wrong", "posthoc_covariance_wrong_augmentation_correct"})
        self.assertEqual(len({row["index"] for row in examples}), 2)
        self.assertTrue(all(row["views"] == [0, 1, 2] for row in examples))


if __name__ == "__main__":
    unittest.main()

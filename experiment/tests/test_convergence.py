"""Convergence diagnostics must reuse immutable features and never touch test."""
import copy
import csv
import json
import os
import shutil
import subprocess
import tarfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import test_experiment as fixtures
from cvml.common import ROOT, digest_file, hash_json, write_json
from cvml.convergence import execute_convergence, load_recorded_features, prepare_reference
from cvml.evaluation import write_csv
from cvml.experiment import execute_experiment
from cvml.results import export_runs
from cvml.tracking import Run


class ConvergenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.fixture = fixtures.ExperimentTest(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.config = self.fixture.root, self.fixture.config
        sources, donors = self.fixture.dataset()
        manifest = self.root / "manifests"
        manifest.mkdir()
        for split in ("train", "val", "test"):
            write_csv(manifest / f"pet_{split}.csv", sources[split], list(sources[split][0]))
            write_csv(manifest / f"dtd_{split}.csv", donors[split], list(donors[split][0]))
        classes = {"0": "breed0", "1": "breed1"}
        write_json(manifest / "classes.json", classes)
        hashes = {path.name: digest_file(path) for path in sorted(manifest.iterdir())}
        fingerprint = hash_json(hashes)
        write_json(manifest / "manifest.json", {"fingerprint": fingerprint, "files": hashes})
        self.baseline = Run(self.config["paths"]["runs"], "run-experiment", self.config, ["CPU baseline fixture"])
        shutil.copytree(manifest, self.baseline.path / "artifacts/manifests")
        with self.baseline.capture():
            execute_experiment(self.config, self.baseline, "cpu", self.fixture.settings, sources, donors,
                               classes, fingerprint, fixtures.TinyDino(), "fixture-weights", 4)

    def reference(self):
        return prepare_reference(self.config, self.baseline.id, [40, 60])

    def test_same_config_required_and_budget_order_checked(self):
        changed = copy.deepcopy(self.config)
        changed["experiment"]["lambdas"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "정확히 같아야"):
            prepare_reference(changed, self.baseline.id, [40, 60])
        for limits in ([], [25], [60, 40], [40, 40]):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                prepare_reference(self.config, self.baseline.id, limits)

    def test_missing_corrupt_and_test_caches_fail_without_rebuilding(self):
        reference = self.reference()
        with self.assertRaisesRegex(ValueError, "test"):
            load_recorded_features(self.config, reference, 11, "test")
        loaded = load_recorded_features(self.config, reference, 11, "train")
        self.assertFalse(loaded["features"].flags.writeable)
        array_path = Path(loaded["path"]) / "features.npy"
        values = np.load(array_path, mmap_mode="r+")
        values[0, 0, 0, 0] += 1
        values.flush()
        del values
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_recorded_features(self.config, reference, 11, "train")
        array_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "재추출하지 않고"):
            load_recorded_features(self.config, reference, 11, "train")
        self.assertFalse(array_path.exists())

    def test_end_to_end_uses_only_recorded_train_val_and_exports_comparisons(self):
        reference = self.reference()
        receipts = []
        for seed in self.config["experiment"]["seeds"]:
            for split in ("train", "val"):
                cache = load_recorded_features(self.config, reference, seed, split)
                receipts.append((Path(cache["path"]) / "features.npy", cache["metadata"]["features_sha256"]))
            test_receipt = json.loads((self.baseline.path / f"artifacts/features_{seed}_test.json").read_text())
            shutil.rmtree(test_receipt["cache_path"])
        # Cached features must suffice even without source images or test caches.
        shutil.rmtree(self.root / "pet")
        shutil.rmtree(self.root / "dtd")
        run = Run(self.config["paths"]["runs"], "check-convergence", self.config, ["CPU convergence fixture"])
        with run.capture(), mock.patch("cvml.features.extract_features", side_effect=AssertionError("no extraction")), \
                mock.patch("cvml.model.load_frozen_model", side_effect=AssertionError("no backbone")):
            summary = execute_convergence(self.config, run, "cpu", reference)
        self.assertTrue(summary["complete"])
        self.assertFalse(summary["test_evaluated"] or summary["features_extracted"] or summary["backbone_loaded"])
        self.assertEqual(summary["feature_caches_reused"], 4)
        self.assertEqual(summary["budgets"]["60"]["grid_candidates"], 16)
        for path, expected in receipts:
            self.assertEqual(digest_file(path), expected)
        with (run.path / "results/fixed_reference_heads.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 36)
        self.assertEqual({int(row["iteration_limit"]) for row in rows}, {25, 40, 60})
        with (run.path / "results/fixed_reference_deltas.csv").open() as stream:
            deltas = list(csv.DictReader(stream))
        self.assertTrue(all(row["same_hyperparameters"] == "True" for row in deltas))
        self.assertTrue(all(float(row["objective_delta"]) <= 1e-8 for row in deltas))
        bundle = export_runs(self.config, [run.id])
        self.assertTrue(bundle.name.startswith("convergence_"))
        with tarfile.open(bundle) as archive:
            names = archive.getnames()
            self.assertTrue(any(name.endswith("results/fixed_reference_deltas.csv") for name in names))
            self.assertFalse(any("/test/predictions.csv" in name or "features.npy" in name for name in names))

    def test_new_slurm_script_wires_diagnostic_and_exports_without_submission(self):
        script = (ROOT / "slurm_script/submit_convergence.sh").read_text()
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
        target = self.root / "convergence.sh"
        text = script.replace('EXPERIMENT_DIR="' + str(ROOT) + '"', 'EXPERIMENT_DIR="' + str(self.root) + '"')
        text = text.replace('CONDA_BASE="/home/nas_main/youngwoo/.miniconda3"', 'CONDA_BASE="' + str(conda) + '"')
        target.write_text(text)
        config = self.root / "test config.json"
        config.write_text("{}")
        for failure in ("none", "check-convergence"):
            log = self.root / (failure + ".calls")
            env = {**os.environ, "SLURM_JOB_ID": "fixture-only", "STUB_BIN": str(binaries),
                   "CALL_LOG": str(log), "FAIL_STAGE": failure}
            result = subprocess.run(["bash", str(target), str(config)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0 if failure == "none" else 7, result.stderr)
            calls = log.read_text().splitlines()
            self.assertEqual([line.split(str(config) + " ", 1)[1].split()[0] for line in calls],
                             ["setup", "doctor", "check-convergence", "export"])
            self.assertIn("--iteration-limits 500 1000", calls[2])
            self.assertTrue(all(line.startswith(str(conda / "envs/r-self2") + "|") for line in calls))


if __name__ == "__main__":
    unittest.main()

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
from cvml.common import ROOT, digest_file, hash_json, write_json, write_npz
from cvml.convergence import execute_convergence, load_recorded_features, prepare_history, prepare_reference
from cvml.evaluation import write_csv
from cvml.experiment import execute_experiment
from cvml.results import export_runs
from cvml.tracking import Run
from cvml.finalization import (DEFAULT_POLICY, load_locked_test_cache, projected_stationarity,
                               stability_decision)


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
            self.assertIn("--iteration-limits 2000 4000", calls[2])
            self.assertIn("--history-run", calls[2])
            self.assertIn("--finalize-test", calls[2])
            self.assertTrue(all(line.startswith(str(conda / "envs/r-self2") + "|") for line in calls))

    def test_history_continues_at_latest_budget_without_repeating_old_fits(self):
        reference = self.reference()
        previous = Run(self.config["paths"]["runs"], "check-convergence", self.config, ["CPU history fixture"])
        with previous.capture():
            execute_convergence(self.config, previous, "cpu", reference)
        continued = prepare_reference(self.config, self.baseline.id, [80, 100])
        history = prepare_history(self.config, continued, previous.id)
        run = Run(self.config["paths"]["runs"], "check-convergence", self.config, ["CPU continuation fixture"])
        from cvml.convergence import _fit_candidates

        def checked(*args, **kwargs):
            self.assertIn(args[8]["head_max_iter"], (80, 100))
            return _fit_candidates(*args, **kwargs)

        with run.capture(), mock.patch("cvml.convergence._fit_candidates", side_effect=checked):
            summary = execute_convergence(self.config, run, "cpu", continued, history)
        self.assertEqual(summary["history_run"], previous.id)
        with (run.path / "results/fixed_reference_heads.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({int(row["iteration_limit"]) for row in rows}, {25, 40, 60, 80, 100})
        self.assertEqual(len(rows), 60)
        with (run.path / "results/fixed_reference_deltas.csv").open() as stream:
            changes = list(csv.DictReader(stream))
        self.assertEqual({row["previous_iteration_limit"] for row in changes if row["iteration_limit"] == "80"}, {"60"})

    def test_final_test_requires_all_seed_heads_locked_and_detects_tampering(self):
        import cvml.convergence as convergence
        reference = self.reference()
        run = Run(self.config["paths"]["runs"], "check-convergence", self.config, ["CPU finalization fixture"])
        seen = []
        original_loader = convergence._load_recorded_cache

        def checked(config, ref, seed, split):
            if split == "test":
                lock = json.loads((run.path / "artifacts/final_selection_lock.json").read_text())
                self.assertEqual(set(lock["seeds"]), {"11", "12"})
                self.assertTrue(all(len(methods) == 6 for methods in lock["seeds"].values()))
                self.assertEqual(lock["final_iteration_limit"], 60)
                seen.append(seed)
            return original_loader(config, ref, seed, split)

        def allowed(*args, **kwargs):
            decision = stability_decision(*args, **kwargs)
            # Exercise final evaluation independently of this tiny fixture's convergence.
            decision["eligible"] = True
            for check in decision["checks"]:
                check.update(eligible=True, reasons="")
            return decision

        with run.capture(), mock.patch("cvml.finalization.stability_decision", side_effect=allowed), \
                mock.patch("cvml.convergence._load_recorded_cache", side_effect=checked), \
                mock.patch("cvml.features.extract_features", side_effect=AssertionError("no extraction")), \
                mock.patch("cvml.model.load_frozen_model", side_effect=AssertionError("no backbone")):
            summary = execute_convergence(self.config, run, "cpu", reference, finalization_policy=DEFAULT_POLICY)
        self.assertEqual(seen, [11, 12])
        self.assertTrue(summary["test_evaluated"] and summary["final_evaluation_complete"])
        self.assertEqual(summary["final_iteration_limit"], 60)
        self.assertEqual(summary["feature_caches_reused"], 6)
        self.assertTrue((run.path / "results/final_test/seed_11/test/predictions.csv").is_file())
        bundle = export_runs(self.config, [run.id])
        self.assertTrue(bundle.name.startswith("final_evaluation_"))
        path = run.path / "results/budget_60/seed_12/heads/fg_covariance.npz"
        with np.load(path) as values:
            weight, bias = values["weight"].copy(), values["bias"].copy()
        weight[0, 0] += 1
        write_npz(path, weight=weight, bias=bias)
        with self.assertRaisesRegex(ValueError, "head changed"), \
                mock.patch("cvml.convergence._load_recorded_cache", side_effect=AssertionError("test must not open")):
            load_locked_test_cache(self.config, run, reference, 11, summary["final_selection_lock_sha256"])

    def test_unstable_decision_blocks_test_and_writes_solver_review(self):
        reference = self.reference()
        run = Run(self.config["paths"]["runs"], "check-convergence", self.config, ["CPU blocked fixture"])
        def blocked(*args, **kwargs):
            decision = stability_decision(*args, **kwargs)
            decision["eligible"] = False
            decision["checks"][0].update(eligible=False, reasons="fixture_unstable")
            return decision

        with run.capture(), mock.patch("cvml.finalization.stability_decision", side_effect=blocked), \
                mock.patch("cvml.finalization.evaluate_locked_heads", side_effect=AssertionError("no test evaluation")):
            summary = execute_convergence(self.config, run, "cpu", reference, finalization_policy=DEFAULT_POLICY)
        self.assertFalse(summary["test_evaluated"] or summary["final_evaluation_complete"])
        self.assertEqual(summary["finalization_status"], "blocked_unstable")
        self.assertTrue((run.path / "results/parameterization_termination_review.json").is_file())
        self.assertFalse((run.path / "artifacts/final_selection_lock.json").exists())
        self.assertFalse((run.path / "results/final_test").exists())


class FinalizationPolicyTest(unittest.TestCase):
    def test_projected_gradient_removes_constant_isotropic_penalty(self):
        radius = 2.0
        weight = np.array([[np.sqrt(2), 0, 0, 0], [-np.sqrt(2), 0, 0, 0]])
        head = {"weight": weight, "bias": np.zeros(2)}
        features = np.zeros((4, 3, 4), dtype=np.float32)
        labels = np.array([0, 1, 0, 1])
        result = projected_stationarity(head, features, labels, np.eye(4), radius, 0.5, "cpu")
        self.assertAlmostEqual(result["objective"], np.log(2) + .5)
        self.assertLess(result["projected_gradient_max"], 1e-12)
        head["bias"] = np.array([.5, -.5])
        result = projected_stationarity(head, features, labels, np.eye(4), radius, .5, "cpu")
        self.assertGreater(result["centered_bias_gradient_max"], .1)

    def test_gate_requires_settings_objective_validation_and_stationarity(self):
        key = (11, "fg_augmentation")
        previous = {key: {"radius": 2., "lambda": 0., "objective": .1,
                          "validation_score": .9, "gradient_max": .01, "iteration_limit_reached": True,
                          "iterations": 2000, "evaluations": 2010}}
        current = {key: {**previous[key], "objective": .09999, "validation_score": .9005}}
        diagnostics = [{"iteration_limit": budget, "seed": 11, "method": key[1], "projected_gradient_max": 1e-6}
                       for budget in (2000, 4000)]
        self.assertTrue(stability_decision(previous, current, diagnostics, 2000, 4000, DEFAULT_POLICY)["eligible"])
        for change, reason in (({"lambda": .1}, "selected_settings_changed"),
                               ({"objective": .08}, "objective_not_stable"),
                               ({"validation_score": .91}, "validation_not_stable")):
            altered = {key: {**current[key], **change}}
            decision = stability_decision(previous, altered, diagnostics, 2000, 4000, DEFAULT_POLICY)
            self.assertFalse(decision["eligible"])
            self.assertIn(reason, decision["checks"][0]["reasons"])
        diagnostics[-1]["projected_gradient_max"] = .001
        self.assertFalse(stability_decision(previous, current, diagnostics, 2000, 4000, DEFAULT_POLICY)["eligible"])
        diagnostics[-1]["projected_gradient_max"] = float('nan')
        with self.assertRaises(ValueError):
            stability_decision(previous, current, diagnostics, 2000, 4000, DEFAULT_POLICY)


if __name__ == "__main__":
    unittest.main()

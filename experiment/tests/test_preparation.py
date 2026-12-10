import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cvml.common import ROOT, digest_file, load_config, write_json
from cvml.cli import preparation_lock
from cvml.data import (assert_disjoint, build_manifests, parse_dtd, parse_pet,
                       stratified_split, verify_pet_image)
from cvml.downloads import download, install_component, safe_extract
from cvml.results import export_runs, summarize
from cvml.tracking import Run

try:
    from PIL import Image
except ImportError:
    Image = None


class SandboxTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def config(self):
        config = load_config("configs/server.json")
        config["paths"] = {name: str(self.root / name) for name in ("data", "cache", "runs", "exports")}
        config["data"].update(pet_root=str(self.root / "pet"), dtd_root=str(self.root / "dtd"),
                              image_validation="none")
        return config

    def text(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")
        return path


class SplitsTest(SandboxTest):
    def test_stratification_reproducible_disjoint_order_independent(self):
        rows = [{"source_id": f"c{k}_{i}", "class_id": k} for k in range(3) for i in range(10)]
        train, val = stratified_split(rows, .2, 42)
        self.assertEqual((train, val), stratified_split(list(reversed(rows)), .2, 42))
        self.assertEqual(len(train), 24)
        self.assertEqual(len(val), 6)
        self.assertEqual({r["class_id"] for r in train}, {0, 1, 2})
        self.assertEqual({r["class_id"] for r in val}, {0, 1, 2})
        assert_disjoint({"train": {r["source_id"] for r in train},
                         "val": {r["source_id"] for r in val}})
        self.assertNotEqual(val, stratified_split(rows, .2, 43)[1])

    def test_cannot_split_single_member_class(self):
        with self.assertRaisesRegex(ValueError, "부족"):
            stratified_split([{"class_id": 0, "source_id": "a"}], .2, 42)

    def test_pet_duplicate_id_rejected(self):
        path = self.text("trainval.txt", "Abyssinian_1 1 1 1\nAbyssinian_1 1 1 1\n")
        with self.assertRaisesRegex(ValueError, "중복"):
            parse_pet(path)

    def test_pet_unsafe_id_rejected(self):
        path = self.text("trainval.txt", "../../secret 1 1 1\n")
        with self.assertRaises(ValueError):
            parse_pet(path)

    def test_dtd_duplicate_and_unsafe_paths_rejected(self):
        for content in ["a/x.jpg\na/x.jpg", "../secret.jpg", "/a/x.jpg", "a\\x.jpg", "a/x/y.jpg"]:
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    parse_dtd(self.text("dtd.txt", content))

    def test_overlapping_donor_splits_rejected(self):
        with self.assertRaisesRegex(ValueError, "분할 중복"):
            assert_disjoint({"train": {"a/x.jpg"}, "test": {"a/x.jpg"}})


class DownloadTest(SandboxTest):
    def test_checksum_and_offline_reuse(self):
        original = self.text("source.bin", "actual file")
        target = self.root / "download.bin"
        md5 = digest_file(original, "md5")
        record = download(original.as_uri(), target, expected=md5, algorithm="md5")
        self.assertTrue(record["published_checksum_verified"])
        self.assertEqual(target.read_bytes(), original.read_bytes())
        reused = download(original.as_uri(), target, expected=md5, algorithm="md5", offline=True)
        self.assertEqual(record["sha256"], reused["sha256"])

    def test_observed_hash_detects_modified_cache(self):
        original = self.text("source.bin", "model bytes")
        target = self.root / "weights.bin"
        record = download(original.as_uri(), target)
        self.assertFalse(record["published_checksum_verified"])
        target.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "해시 불일치"):
            download(original.as_uri(), target, offline=True)

    def test_bad_download_never_becomes_completed_file(self):
        original = self.text("source.bin", "corrupt")
        target = self.root / "download.bin"
        with mock.patch("cvml.downloads.time.sleep"):
            with self.assertRaisesRegex(ValueError, "체크섬 불일치"):
                download(original.as_uri(), target, expected="0" * 32, algorithm="md5")
        self.assertFalse(target.exists())
        self.assertFalse(target.with_name("download.bin.receipt.json").exists())

    def test_partial_transfer_is_not_accepted(self):
        class Response(io.BytesIO):
            headers = {"Content-Length": "100"}
        target = self.root / "download.bin"
        with mock.patch("cvml.downloads.urllib.request.urlopen", side_effect=lambda *a, **k: Response(b"short")), \
                mock.patch("cvml.downloads.time.sleep"):
            with self.assertRaisesRegex(OSError, "길이 불일치"):
                download("https://example.test/data", target)
        self.assertFalse(target.exists())

    def test_offline_missing_fails_without_network(self):
        with mock.patch("cvml.downloads.urllib.request.urlopen") as network:
            with self.assertRaises(FileNotFoundError):
                download("https://example.test/data", self.root / "missing", offline=True)
            network.assert_not_called()

    def archive(self, name, kind="file"):
        path = self.root / "test.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            info = tarfile.TarInfo(name)
            if kind == "link":
                info.type = tarfile.SYMTYPE
                info.linkname = "/tmp/target"
                tar.addfile(info)
            elif kind == "hardlink":
                info.type = tarfile.LNKTYPE
                info.linkname = "data/file"
                tar.addfile(info)
            else:
                info.size = 3
                tar.addfile(info, io.BytesIO(b"abc"))
        return path

    def test_unsafe_tar_members_rejected_before_write(self):
        for name, kind in [("../outside", "file"), ("/outside", "file"),
                           ("a\\outside", "file"), ("data/link", "link"),
                           ("data/hardlink", "hardlink")]:
            with self.subTest(name=name, kind=kind):
                target = self.root / "extract"
                with self.assertRaises(ValueError):
                    safe_extract(self.archive(name, kind), target)
                self.assertEqual(list(target.rglob("*")), [])

    def test_atomic_install_and_existing_user_data_preserved(self):
        archive = self.archive("images/file")
        origin = {"sha256": digest_file(archive)}
        target = self.root / "pet/images"
        install_component(archive, target, "images", origin)
        self.assertEqual((target / "file").read_bytes(), b"abc")
        install_component(archive, target, "images", origin)
        user_data = self.root / "other/images"
        user_data.mkdir(parents=True)
        (user_data / "own").write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "기존 데이터"):
            install_component(archive, user_data, "images", origin)
        self.assertEqual((user_data / "own").read_bytes(), b"keep")


class ManifestTest(SandboxTest):
    def fixture(self):
        config = self.config()
        train, test = [], []
        for k, name in enumerate(["Abyssinian", "Bengal"], 1):
            for i in range(1, 6):
                source = f"{name}_{i}"
                row = f"{source} {k} 1 {k}\n"
                (test if i == 5 else train).append(row)
                self.text(f"pet/images/{source}.jpg", "image " + source)
                self.text(f"pet/annotations/trimaps/{source}.png", "mask " + source)
        self.text("pet/annotations/trainval.txt", "".join(train))
        self.text("pet/annotations/test.txt", "".join(test))
        for split in ("train", "val", "test"):
            items = [f"{texture}/{split}.jpg" for texture in ("banded", "bumpy")]
            self.text(f"dtd/labels/{split}1.txt", "\n".join(items))
            for item in items:
                self.text(f"dtd/images/{item}", "texture " + item)
        return config

    def build(self, config):
        run = Run(config["paths"]["runs"], "prepare-data", config, ["fixture"])
        with run.capture():
            result = build_manifests(config, run, expected_pet=(8, 2, 2), expected_dtd=(2, 2))
        return run, result

    def test_manifest_relocation_independent_and_changes_detected(self):
        config = self.fixture()
        first_run, first = self.build(config)
        second_run, second = self.build(config)
        self.assertEqual(first["manifest_fingerprint"], second["manifest_fingerprint"])
        manifests = first_run.path / "artifacts/manifests"
        for name in ["pet_train.csv", "pet_val.csv", "pet_test.csv", "dtd_train.csv", "dtd_val.csv", "dtd_test.csv"]:
            self.assertTrue((manifests / name).is_file())
            self.assertNotIn(str(self.root), (manifests / name).read_text())
        self.assertFalse(first["data_integrity_passed"])
        old_root = self.root
        relocated = old_root / "moved"
        relocated.mkdir()
        for name in ("pet", "dtd"):
            shutil.copytree(old_root / name, relocated / name)
        moved_config = copy.deepcopy(config)
        moved_config["data"].update(pet_root=str(relocated / "pet"), dtd_root=str(relocated / "dtd"))
        _, third = self.build(moved_config)
        self.assertEqual(first["manifest_fingerprint"], third["manifest_fingerprint"])
        (old_root / "pet/images/Abyssinian_1.jpg").write_bytes(b"changed")
        _, fourth = self.build(config)
        self.assertNotEqual(first["manifest_fingerprint"], fourth["manifest_fingerprint"])

    def test_corrupt_manifest_cannot_be_reused(self):
        config = self.fixture()
        _, first = self.build(config)
        (Path(first["manifest_directory"]) / "pet_train.csv").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "manifest 변조"):
            self.build(config)

    def test_corrupt_manifest_index_rejected(self):
        config = self.fixture()
        _, first = self.build(config)
        write_json(Path(first["manifest_directory"]) / "manifest.json", {"files": {}})
        with self.assertRaisesRegex(ValueError, "manifest 인덱스"):
            self.build(config)

    def test_train_test_overlap_blocked(self):
        config = self.fixture()
        self.text("pet/annotations/test.txt", "Abyssinian_1 1 1 1\nBengal_5 2 1 2\n")
        with self.assertRaisesRegex(ValueError, "분할 중복"):
            self.build(config)

    def test_inconsistent_class_mapping_blocked(self):
        config = self.fixture()
        self.text("pet/annotations/test.txt", "Abyssinian_5 2 1 1\nBengal_5 1 1 2\n")
        with self.assertRaisesRegex(ValueError, "일관되지"):
            self.build(config)


@unittest.skipIf(Image is None, "Pillow 미설치: 서버 또는 별도 설치 환경에서 검증")
class TrimapTest(SandboxTest):
    def images(self, labels):
        image, mask = self.root / "image.jpg", self.root / "mask.png"
        Image.new("RGB", (2, 2)).save(image)
        m = Image.new("P", (2, 2))
        # Labels are valid palette indices even though their visual greyscale is not 1/2/3.
        m.putpalette([v for i in range(256) for v in (255 - i, 0, i)])
        m.putdata(labels)
        m.save(mask)
        return image, mask

    def test_palette_indices_preserved(self):
        verify_pet_image(*self.images([1, 2, 3, 1]))

    def test_invalid_label_rejected(self):
        with self.assertRaisesRegex(ValueError, "label 오류"):
            verify_pet_image(*self.images([0, 2, 3, 1]))

    def test_mismatched_dimensions_rejected(self):
        image, mask = self.images([1, 2, 3, 1])
        Image.new("RGB", (3, 2)).save(image)
        with self.assertRaisesRegex(ValueError, "크기"):
            verify_pet_image(image, mask)


class TrackingTest(SandboxTest):
    def test_concurrent_preparation_blocked_and_lock_released(self):
        with mock.patch("cvml.cli.ROOT", self.root):
            with preparation_lock():
                with self.assertRaisesRegex(RuntimeError, "실행 중"):
                    with preparation_lock():
                        self.fail("동시 실행이 허용됨")
            with preparation_lock():
                pass

    def test_failure_logs_and_return_archive(self):
        config = self.config()
        run = Run(config["paths"]["runs"], "fixture", config, ["fixture"])
        with self.assertRaisesRegex(RuntimeError, "expected failure"):
            with run.capture():
                print("before failure")
                raise RuntimeError("expected failure")
        record = json.loads((run.path / "run.json").read_text())
        self.assertEqual(record["status"], "failed")
        self.assertIn("before failure", (run.path / "console.log").read_text())
        self.assertIn("expected failure", (run.path / "error.txt").read_text())
        self.assertTrue((run.path / "code/run.py").is_file())
        self.assertEqual(summarize(config)[0]["status"], "failed")
        bundle = export_runs(config, [run.id])
        with tarfile.open(bundle) as tar:
            manifest = json.load(tar.extractfile("export_manifest.json"))
            self.assertIn(run.id, tar.extractfile("runs/index.csv").read().decode())
            for name, expected in manifest["files"].items():
                self.assertEqual(hashlib.sha256(tar.extractfile(name).read()).hexdigest(), expected)
            self.assertTrue(any(n.endswith("error.txt") for n in tar.getnames()))
            self.assertFalse(any("datasets/" in n or ".venv/" in n for n in tar.getnames()))

    def test_run_ids_do_not_overwrite(self):
        config = self.config()
        a = Run(config["paths"]["runs"], "x", config, [])
        b = Run(config["paths"]["runs"], "x", config, [])
        self.assertNotEqual(a.id, b.id)
        self.assertTrue(a.path.exists() and b.path.exists())

    def test_export_rejects_traversal_and_running(self):
        config = self.config()
        run = Run(config["paths"]["runs"], "fixture", config, [])
        for run_id in ["../secret", "/tmp/secret", run.id]:
            with self.subTest(run_id=run_id):
                with self.assertRaises(ValueError):
                    export_runs(config, [run_id])

    def test_copied_folder_runs_from_unrelated_cwd_and_records_missing_torch(self):
        portable = self.root / "portable"
        shutil.copytree(ROOT, portable,
                        ignore=shutil.ignore_patterns(".venv", "__pycache__", ".preparation.lock",
                                                      "data", "cache", "runs", "exports", "tokens", "slurm_log"))
        # The folder copy contains all code/config, but no project-parent files.
        unrelated = self.root / "unrelated"
        unrelated.mkdir()
        help_result = subprocess.run([sys.executable, str(portable / "run.py"), "--help"],
                                     cwd=unrelated, capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.root / "no-packages")
        # -S deliberately removes site packages; failure must be recorded and nonzero.
        result = subprocess.run([sys.executable, "-S", str(portable / "run.py"), "doctor", "--require-cuda"],
                                cwd=unrelated, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        runs = list((portable / "runs").glob("*/run.json"))
        self.assertEqual(len(runs), 1)
        self.assertEqual(json.loads(runs[0].read_text())["status"], "failed")
        self.assertFalse(json.loads((runs[0].parent / "artifacts/doctor.json").read_text())["passed"])
        returned = subprocess.run([sys.executable, "-S", str(portable / "run.py"), "export", "--all"],
                                  cwd=unrelated, capture_output=True, text=True)
        self.assertEqual(returned.returncode, 0, returned.stderr)
        self.assertEqual(len(list((portable / "exports").glob("*.tar.gz"))), 1)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Save reproducible local verification evidence without running GPU experiments."""
import compileall
import contextlib
import datetime as dt
import json
import platform
import subprocess
import sys
import time
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from cvml.common import code_files, digest_file, write_json


def main():
    target = root / "validation"
    target.mkdir(exist_ok=True)
    started = time.perf_counter()
    compiled = compileall.compile_dir(root / "cvml", quiet=1)
    shell_files = sorted((root / "scripts").glob("*.sh")) + sorted((root / "slurm_script").glob("*.sh"))
    shell_files += sorted((root / "slurm_script").glob("*.sbatch"))
    shell_checks = {str(path.relative_to(root)): subprocess.run(
        ["bash", "-n", str(path)], capture_output=True, text=True) for path in shell_files}
    shell_passed = all(check.returncode == 0 for check in shell_checks.values())
    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    with (target / "local_tests.log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    successful = result.wasSuccessful() and compiled and shell_passed
    record = {"schema_version": 1, "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "scope": "local fixtures and portability; not real datasets or GPU experiments",
              "python": sys.version, "platform": platform.platform(),
              "unittest": {"run": result.testsRun, "failures": len(result.failures),
                           "errors": len(result.errors), "skipped": len(result.skipped)},
              "compile_passed": compiled, "bash_syntax_passed": shell_passed,
              "bash_error": {name: check.stderr for name, check in shell_checks.items() if check.returncode},
              "shell_files_checked": list(shell_checks), "passed": successful,
              "elapsed_seconds": round(time.perf_counter() - started, 3),
              "real_data_downloaded": False, "gpu_execution_verified": False,
              "code_sha256": {p.relative_to(root).as_posix(): digest_file(p) for p in code_files()},
              "test_log_sha256": digest_file(target / "local_tests.log")}
    write_json(target / "local_checks.json", record)
    print(json.dumps({k: record[k] for k in ("passed", "unittest", "elapsed_seconds")}, ensure_ascii=False))
    print(f"검증 기록: {target}")
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())

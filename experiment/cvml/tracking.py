import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from .common import ROOT, code_files, digest_file, json_bytes, write_json


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def basic_environment():
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "machine": platform.machine(),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "slurm": {name: os.environ[name] for name in
                      ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_QOS", "SLURM_JOB_PARTITION",
                       "SLURM_CPUS_PER_TASK", "SLURM_CPUS_PER_GPU", "SLURM_MEM_PER_NODE",
                       "SLURM_JOB_GPUS", "SLURM_JOB_NODELIST") if name in os.environ},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "packages": dict(sorted((d.metadata["Name"], d.version)
                                    for d in importlib.metadata.distributions()
                                    if d.metadata["Name"]))}


class Tee:
    def __init__(self, console, logfile):
        self.console, self.logfile = console, logfile

    def write(self, value):
        self.console.write(value)
        self.logfile.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        self.logfile.flush()


class Run:
    def __init__(self, runs_root, stage, config, argv):
        timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.id = f"{timestamp}_{stage}_{uuid.uuid4().hex[:6]}"
        self.path = Path(runs_root) / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "artifacts").mkdir()
        (self.path / "results").mkdir()
        self.started = time.monotonic()
        self.record = {"schema_version": 1, "run_id": self.id, "stage": stage,
                       "status": "running", "started_at_utc": utc_now(),
                       "argv": argv, "working_directory": str(Path.cwd()),
                       "experiment_root": str(ROOT),
                       "config_sha256": hashlib.sha256(json_bytes(config)).hexdigest()}
        write_json(self.path / "config.json", config)
        snapshot = self.path / "code"
        hashes = {}
        for source in code_files():
            relative = source.relative_to(ROOT)
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            hashes[str(relative)] = digest_file(source)
        write_json(self.path / "code_manifest.json", hashes)
        write_json(self.path / "environment.json", basic_environment())
        self.save()

    def save(self):
        write_json(self.path / "run.json", self.record)

    def event(self, name, **values):
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at_utc": utc_now(), "event": name, **values},
                               ensure_ascii=False) + "\n")

    def command(self, argv, **kwargs):
        self.event("subprocess", argv=list(map(str, argv)))
        print("실행:", " ".join(map(str, argv)), flush=True)
        with subprocess.Popen(list(map(str, argv)), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1,
                              **kwargs) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, argv)

    @contextlib.contextmanager
    def capture(self):
        print(f"실행 ID: {self.id}\n기록: {self.path}", flush=True)
        with (self.path / "console.log").open("a", encoding="utf-8") as logfile:
            with contextlib.redirect_stdout(Tee(sys.stdout, logfile)), \
                    contextlib.redirect_stderr(Tee(sys.stderr, logfile)):
                try:
                    yield self
                except BaseException as exc:
                    self.record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt)
                                       else "failed", error=f"{type(exc).__name__}: {exc}")
                    (self.path / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                    traceback.print_exc()
                    raise
                else:
                    self.record["status"] = "completed"
                finally:
                    self.record.update(finished_at_utc=utc_now(),
                                       elapsed_seconds=round(time.monotonic() - self.started, 3))
                    self.save()

    def result(self, value):
        write_json(self.path / "results" / "summary.json", value)
        self.event("result", **value)

import csv
import hashlib
import io
import json
import tarfile
import uuid
from pathlib import Path

from .common import digest_file, json_bytes, resolve_path
from .tracking import utc_now

INDEX_FIELDS = ["run_id", "stage", "status", "started_at_utc", "elapsed_seconds", "config_sha256",
                "manifest_fingerprint", "weights_sha256", "error"]


def index_csv(records):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=INDEX_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


def summarize(config):
    root = resolve_path(config["paths"]["runs"])
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(root.glob("*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        summary_path = path.parent / "results/summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        records.append({"run_id": run["run_id"], "stage": run["stage"], "status": run["status"],
                        "started_at_utc": run["started_at_utc"],
                        "elapsed_seconds": run.get("elapsed_seconds", ""),
                        "config_sha256": run["config_sha256"],
                        "manifest_fingerprint": summary.get("manifest_fingerprint", ""),
                        "weights_sha256": summary.get("weights_sha256", ""),
                        "error": run.get("error", "")})
    temporary = root / "index.csv.tmp"
    temporary.write_text(index_csv(records), encoding="utf-8")
    temporary.replace(root / "index.csv")
    return records


def export_runs(config, run_ids=None, export_all=False, job_id=None):
    root = resolve_path(config["paths"]["runs"])
    records = summarize(config)
    selected = set(run_ids or [])
    skipped = []
    if export_all:
        selected = {r["run_id"] for r in records if r["status"] != "running"}
        skipped = [r["run_id"] for r in records if r["status"] == "running"]
    if job_id is not None:
        if run_ids or export_all:
            raise ValueError("job-id는 다른 export 선택 옵션과 함께 사용할 수 없습니다.")
        matching = []
        for record in records:
            environment_path = root / record["run_id"] / "environment.json"
            if environment_path.is_file() and str(json.loads(environment_path.read_text()).get("slurm", {}).get("SLURM_JOB_ID")) == str(job_id):
                matching.append(record)
        selected = {record["run_id"] for record in matching if record["status"] != "running"}
        skipped = [record["run_id"] for record in matching if record["status"] == "running"]
    if not selected:
        raise ValueError("내보낼 종료된 실행이 없습니다. --run-id ID 또는 --all을 지정하세요.")
    files = {}
    for run_id in sorted(selected):
        if Path(run_id).name != run_id or run_id in {".", ".."} or "\\" in run_id:
            raise ValueError("run-id에는 폴더 이름만 지정하세요.")
        directory = root / run_id
        if directory.is_symlink() or not directory.resolve().is_relative_to(root):
            raise ValueError("runs 외부 경로는 내보낼 수 없습니다.")
        record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if record["status"] == "running":
            raise ValueError(f"실행 중인 폴더는 내보내지 않습니다: {run_id}")
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"반환 파일에 심볼릭 링크가 있습니다: {path}")
            if path.is_file():
                files["runs/" + path.relative_to(root).as_posix()] = path
    generated = {"runs/index.csv": index_csv([r for r in records if r["run_id"] in selected]).encode("utf-8")}
    metadata = {"schema_version": 1, "exported_at_utc": utc_now(), "run_ids": sorted(selected),
                "skipped_running_run_ids": skipped,
                "files": {**{name: digest_file(path) for name, path in files.items()},
                          **{name: hashlib.sha256(payload).hexdigest() for name, payload in generated.items()}},
                "excludes": ["full raw datasets (selected qualitative samples may be included)", "backbone weights", "venv", "shared feature caches"],
                "slurm_job_scope": str(job_id) if job_id is not None else None}
    exports = resolve_path(config["paths"]["exports"])
    exports.mkdir(parents=True, exist_ok=True)
    tag = utc_now().replace(":", "").replace("-", "").replace("+", "_")
    stages = {record["stage"] for record in records if record["run_id"] in selected}
    prefix = "convergence" if "check-convergence" in stages else "experiment" if "run-experiment" in stages else "preparation"
    if "evaluate-frozen" in stages:
        prefix = "final_evaluation"
    for run_id in selected:
        summary_path = root / run_id / "results/summary.json"
        if summary_path.is_file() and json.loads(summary_path.read_text()).get("finalization_status") == "evaluated":
            prefix = "final_evaluation"
            break
    destination = exports / f"{prefix}_{tag}_{uuid.uuid4().hex[:6]}.tar.gz"
    partial = destination.with_name(destination.name + ".part")
    with tarfile.open(partial, "w:gz") as archive:
        for name, path in files.items():
            archive.add(path, arcname=name, recursive=False)
        for name, payload in generated.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        payload = json_bytes(metadata)
        info = tarfile.TarInfo("export_manifest.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    partial.replace(destination)
    sha = digest_file(destination)
    destination.with_name(destination.name + ".sha256").write_text(
        f"{sha}  {destination.name}\n", encoding="utf-8")
    print(f"반환용 묶음: {destination}\nSHA256: {sha}")
    if skipped:
        print("running 상태로 제외된 실행:", ", ".join(skipped))
    return destination

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import ROOT, write_json


def validate_environment(config):
    if platform.system() != "Linux":
        raise RuntimeError("서버 환경 확인은 Linux에서 진행하세요.")
    if sys.version_info[:2] not in {(3, 10), (3, 11), (3, 12)}:
        raise RuntimeError("Python 3.10~3.12가 필요합니다.")
    expected = config["environment"]
    prefix_value = os.environ.get("CONDA_PREFIX")
    if (not prefix_value or Path(prefix_value).name != expected["conda_env"]
            or Path(sys.prefix).resolve() != Path(prefix_value).resolve()):
        raise RuntimeError(f"conda activate {expected['conda_env']} 후 해당 환경의 python을 사용하세요.")
    versions = {name: importlib.metadata.version(name) for name in expected["packages"]}
    mismatches = {name: {"expected": version, "actual": versions[name]}
                  for name, version in expected["packages"].items() if versions[name] != version}
    if mismatches:
        raise RuntimeError(f"설정과 패키지 버전이 다릅니다. 환경을 자동 변경하지 않습니다: {mismatches}")
    return {"conda_env": expected["conda_env"], "conda_prefix": prefix_value,
            "selected_python": list(sys.version_info[:3]), "packages": versions,
            "cuda_runtime_target": expected["cuda_runtime"]}


def setup_environment(config, run):
    report = validate_environment(config)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (run.path / "artifacts" / "pip-freeze.txt").write_text(freeze, encoding="utf-8")
    run.result({"kind": "environment_snapshot", **report, "packages_installed": False,
                "gpu_execution_verified": False, "next_stage": "doctor --require-cuda"})


def doctor(config, run, require_cuda):
    report = {"kind": "environment_check", "require_cuda": require_cuda,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "cuda_operation_passed": False, "passed": False,
              "cpu_count": os.cpu_count(), "disk_free_bytes": shutil.disk_usage(ROOT).free}
    report["cpu_model"] = platform.processor()
    report["host_ram_total_bytes"] = None
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                report["cpu_model"] = line.split(":", 1)[1].strip()
                break
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                # Physical host RAM; a scheduler/container may grant a smaller amount.
                report["host_ram_total_bytes"] = int(line.split()[1]) * 1024
                break
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run([nvidia_smi, "--query-gpu=index,name,driver_version,memory.total",
                                     "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
            report["nvidia_smi"] = {"returncode": result.returncode, "stdout": result.stdout,
                                     "stderr": result.stderr}
        except subprocess.TimeoutExpired:
            report["nvidia_smi"] = {"error": "timeout after 30 seconds"}
    else:
        report["nvidia_smi"] = None
    try:
        import numpy
        import PIL
        import torch
        import torchvision
        report.update(torch=torch.__version__, torchvision=torchvision.__version__,
                      numpy=numpy.__version__, pillow=PIL.__version__,
                      torch_cuda_runtime=torch.version.cuda,
                      cuda_available=torch.cuda.is_available())
        report["environment"] = validate_environment(config)
        if torch.version.cuda != config["environment"]["cuda_runtime"]:
            raise RuntimeError("PyTorch CUDA runtime이 설정과 다릅니다.")
        if torch.cuda.is_available():
            report["compiled_cuda_architectures"] = torch.cuda.get_arch_list()
            report["devices"] = [{"index": i, "name": torch.cuda.get_device_name(i),
                                   "capability": list(torch.cuda.get_device_capability(i)),
                                   "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                                  for i in range(torch.cuda.device_count())]
            start = time.perf_counter()
            # Exercise CUDA kernels and cuBLAS instead of trusting a device-name string.
            a = torch.ones((64, 64), device="cuda:0")
            b = (a @ a).sum()
            torch.cuda.synchronize(0)
            if b.item() != 262144.0:
                raise RuntimeError("CUDA 행렬 연산 결과 불일치")
            report.update(cuda_operation_passed=True,
                          cuda_operation_seconds=time.perf_counter() - start)
        elif require_cuda:
            raise RuntimeError("CUDA를 사용할 수 없습니다. 서버 GPU 할당·드라이버·설치 로그를 확인하세요.")
        report["passed"] = True
        report["gpu_ready"] = report["cuda_operation_passed"]
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(run.path / "artifacts" / "doctor.json", report)
        run.result(report)

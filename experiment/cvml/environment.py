import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .common import ROOT, write_json


def setup_environment(run, python_command):
    if platform.system() != "Linux":
        raise RuntimeError("CUDA 실행 환경 설치는 Linux 서버에서 진행하세요.")
    executable = shutil.which(python_command)
    if not executable:
        raise FileNotFoundError(f"Python 실행 파일 없음: {python_command}. Python 3.11을 권장합니다.")
    version = json.loads(subprocess.check_output(
        [executable, "-c", "import sys,json;print(json.dumps(list(sys.version_info[:3])))"], text=True))
    if tuple(version[:2]) not in {(3, 10), (3, 11), (3, 12)}:
        raise RuntimeError(f"Python 3.10~3.12가 필요합니다. 선택된 버전: {version}")
    environment = ROOT / ".venv"
    interpreter = environment / "bin/python"
    if environment.exists():
        if not (environment / "pyvenv.cfg").is_file() or not interpreter.is_file():
            raise RuntimeError(".venv가 정상적인 가상환경이 아닙니다. 별도 보관 후 다시 실행하세요.")
        existing = json.loads(subprocess.check_output(
            [str(interpreter), "-c", "import sys,json;print(json.dumps(list(sys.version_info[:2])))"], text=True))
        if existing != version[:2]:
            raise RuntimeError("기존 .venv와 요청한 Python 버전이 다릅니다. 새 폴더에서 준비하세요.")
    else:
        run.command([executable, "-m", "venv", str(environment)])
    run.command([interpreter, "-m", "pip", "--isolated", "--no-cache-dir", "install", "--index-url",
                 "https://pypi.org/simple", "pip==25.1.1"])
    run.command([interpreter, "-m", "pip", "--isolated", "--no-cache-dir", "install", "-r",
                 ROOT / "requirements/torch-cu128.txt"])
    run.command([interpreter, "-m", "pip", "--isolated", "--no-cache-dir", "install", "--index-url",
                 "https://pypi.org/simple", "-r", ROOT / "requirements/base.txt"])
    run.command([interpreter, "-m", "pip", "check"])
    freeze = subprocess.check_output([str(interpreter), "-m", "pip", "freeze"], text=True)
    (run.path / "artifacts" / "pip-freeze.txt").write_text(freeze, encoding="utf-8")
    run.result({"kind": "environment_install", "venv": str(environment),
                "selected_python": version, "cuda_runtime_target": "12.8",
                "gpu_execution_verified": False, "next_stage": "doctor --require-cuda"})


def doctor(run, require_cuda):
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
        expected = {"torch": "2.7.1", "torchvision": "0.22.1", "numpy": "2.2.6", "pillow": "11.3.0"}
        if any(str(report[key]).split("+")[0] != value for key, value in expected.items()):
            raise RuntimeError("패키지 버전이 고정된 requirements와 다릅니다.")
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

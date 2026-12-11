import argparse
import contextlib
import fcntl
import signal
import sys

from .common import ROOT, load_config, resolve_path
from .tracking import Run


@contextlib.contextmanager
def termination_handler():
    def interrupted(signum, frame):
        raise KeyboardInterrupt("SIGTERM")
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@contextlib.contextmanager
def preparation_lock():
    # Kernel releases flock even on SIGKILL; the file itself is not a stale lock.
    with (ROOT / ".preparation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("다른 준비 명령이 실행 중입니다. 해당 실행이 끝난 뒤 다시 시도하세요.") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def parser():
    p = argparse.ArgumentParser(description="고정 DINO / Pet / DTD 준비·배경 강건성 실험")
    p.add_argument("--config", default="configs/server.json", help="experiment 기준 설정 경로")
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("setup", help="기존 Conda 환경 버전 확인·기록 (패키지 설치 없음)")
    doctor = sub.add_parser("doctor", help="패키지 및 실제 CUDA 연산 점검")
    doctor.add_argument("--require-cuda", action="store_true")
    data = sub.add_parser("prepare-data", help="데이터 다운로드·검증·고정 source 분할")
    data.add_argument("--offline", action="store_true", help="기존 데이터만 검사; 다운로드하지 않음")
    model = sub.add_parser("prepare-model", help="고정 commit의 DINO 소스·가중치 준비")
    model.add_argument("--offline", action="store_true")
    smoke = sub.add_parser("smoke-model", help="고정 DINO의 합성 입력 1회 forward 확인")
    smoke.add_argument("--device", default="cuda:0", help="cuda:0 또는 cpu")
    experiment = sub.add_parser("run-experiment", help="고정 특징 분류기 학습·배경 교체 평가")
    experiment.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    experiment.add_argument("--pilot", action="store_true", help="작은 train/val 부분집합만 검사; test 미평가")
    convergence = sub.add_parser("check-convergence", help="캐시로 반복 상한 비교; 안정성 통과 후 선택적으로 최종 test 평가")
    convergence.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    convergence.add_argument("--reference-run", required=True, help="비교할 완료된 run-experiment 실행 ID")
    convergence.add_argument("--iteration-limits", type=int, nargs="+", default=[500, 1000])
    convergence.add_argument("--history-run", help="이어받을 완료된 train/val 수렴 점검 실행 ID")
    convergence.add_argument("--finalize-test", action="store_true", help="마지막 두 예산의 안정성을 통과한 경우에만 head 잠금 후 test 평가")
    convergence.add_argument("--objective-rtol", type=float, default=0.001)
    convergence.add_argument("--objective-atol", type=float, default=1e-7)
    convergence.add_argument("--validation-atol", type=float, default=0.001, help="검증 점수 허용 변화, 0~1 단위")
    convergence.add_argument("--projected-gradient-tol", type=float, default=1e-5)
    frozen = sub.add_parser("evaluate-frozen", help="저장된 head만 고정해 추가 학습 없이 test·정성 분석 평가")
    frozen.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    frozen.add_argument("--source-run", required=True, help="평가할 head가 저장된 완료된 수렴 진단 실행 ID")
    frozen.add_argument("--head-budget", type=int, default=4000)
    frozen.add_argument("--accept-unresolved-convergence", action="store_true", help="미통과 수렴 판정을 보존하고 해당 head의 평가를 명시적으로 수용")
    frozen.add_argument("--qualitative-per-class", type=int, default=1)
    frozen.add_argument("--qualitative-disagreements", type=int, default=3, help="seed마다 양방향 불일치 예시를 각각 최대 N개 추가")
    sub.add_parser("list-runs", help="실행 목록과 runs/index.csv 갱신")
    export = sub.add_parser("export", help="분석용 실행 기록을 tar.gz로 묶기")
    choice = export.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true", help="종료된 모든 실행")
    choice.add_argument("--run-id", action="append", help="반환할 실행 ID; 여러 번 지정 가능")
    choice.add_argument("--job-id", help="해당 Slurm job에서 생성된 종료 실행만 반환")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        config = load_config(args.config)
        from .results import export_runs, summarize
        if args.stage == "list-runs":
            for record in summarize(config):
                print(record["run_id"], record["stage"], record["status"], record["elapsed_seconds"])
            return 0
        if args.stage == "export":
            export_runs(config, args.run_id, args.all, args.job_id)
            return 0
        with preparation_lock():
            run = Run(resolve_path(config["paths"]["runs"]), args.stage, config,
                      [sys.executable, str(ROOT / "run.py"), *(argv if argv is not None else sys.argv[1:])])
            try:
                with run.capture(), termination_handler():
                    if args.stage == "setup":
                        from .environment import setup_environment
                        setup_environment(config, run)
                    elif args.stage == "doctor":
                        from .environment import doctor
                        doctor(config, run, args.require_cuda)
                    elif args.stage == "prepare-data":
                        from .data import prepare_data
                        prepare_data(config, run, args.offline)
                    elif args.stage == "prepare-model":
                        from .model import prepare_model
                        prepare_model(config, run, args.offline)
                    elif args.stage == "smoke-model":
                        from .model import smoke_model
                        smoke_model(config, run, args.device)
                    elif args.stage == "run-experiment":
                        from .experiment import run_experiment
                        run_experiment(config, run, args.device, args.pilot)
                    elif args.stage == "check-convergence":
                        from .convergence import run_convergence
                        policy = {"objective_rtol": args.objective_rtol, "objective_atol": args.objective_atol,
                                  "validation_atol": args.validation_atol,
                                  "projected_gradient_tol": args.projected_gradient_tol} if args.finalize_test else None
                        run_convergence(config, run, args.device, args.reference_run, args.iteration_limits,
                                        args.history_run, policy)
                    elif args.stage == "evaluate-frozen":
                        from .frozen_evaluation import run_frozen_evaluation
                        run_frozen_evaluation(config, run, args.device, args.source_run, args.head_budget,
                                              args.accept_unresolved_convergence, args.qualitative_per_class,
                                              args.qualitative_disagreements)
            finally:
                summarize(config)
        print(f"완료: {run.id}")
        return 0
    except KeyboardInterrupt:
        print("실행이 중단되었습니다. 로그와 완료된 캐시를 보존했습니다.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"실패: {exc}", file=sys.stderr)
        return 1

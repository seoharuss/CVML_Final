# CVML 실험 — B200 1장

**`experiment/`만 서버로 복사하면 실행할 수 있다.** Oxford-IIIT Pet의 정답 trimap과 DTD 배경을 사용해 고정 DINOv2 특징 분류기의 배경 민감도를 비교한다. 데이터·모델 준비, 배경 합성, 특징 추출, 6개 비교 방법의 학습·검증·테스트 평가와 분석용 내보내기를 구현했다. 연구 조건은 [PROTOCOL.md](PROTOCOL.md)에 정리했다.

## 서버에서 제출

```bash
cd /home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment
mkdir -p slurm_log
sbatch slurm_script/submit.sh
```

[slurm_script/submit.sh](slurm_script/submit.sh)는 `#SBATCH` 헤더가 있는 단일 작업스크립트다. **현재 기본값 `EXPERIMENT_MODE="full"`은 본 실험을 실행한다.** 작업 안에서 Conda **`r-self2`**를 자동 활성화한다. 패키지는 자동 설치·변경하지 않는다.

| 스크립트 상단 설정 | 값 |
|---|---|
| GPU | `--gres=gpu:1` |
| CPU | `--cpus-per-gpu=8` |
| 메모리 | `--mem=16G` |
| 시간 상한 | `--time=12:00:00` |
| QoS | `--qos=own` |

다른 경로로 옮겼다면 헤더의 작업·로그 경로와 본문의 `EXPERIMENT_DIR`, `CONDA_BASE`도 수정한다. Slurm은 스크립트 시작 전에 로그 파일을 열기 때문에 첫 제출 전에 `slurm_log/`가 있어야 한다. `bash slurm_script/submit.sh`로 로그인 노드에서 직접 실행하면 중단한다. `--export=NONE`을 사용하며 `CUDA_VISIBLE_DEVICES`를 변경하지 않는다.

실행 순서는 **환경 검사 → CUDA 연산 검사 → 준비된 데이터·모델의 오프라인 무결성 검사 → train/val 특징 추출·분류기 선택 → 모든 seed의 선택 확정 → 최종 test 평가 → 내보내기**다. 실패한 경우에도 종료된 실행 기록을 내보낸다. 작업 `331541`에서 B200 본 실험은 8분 59초 만에 완료됐다. 최종 선택한 head 18개는 모두 250 iteration 상한에 도달해 별도의 수렴 확인 대상이다. 향후 실행 시간·메모리는 변경된 조건에 따라 달라질 수 있다.

본문 상단의 `EXPERIMENT_MODE`로 세 가지 실행을 선택한다.

| 모드 | 작업 |
|---|---|
| `full` | 전체 train/val/test, 3개 seed, 6개 방법의 본 실험 |
| `pilot` | 품종별 train 최대 2장·val 최대 1장, 첫 seed, 배경 쌍 1개, 작은 탐색 범위; test 특징 추출·평가 없음 |
| `prepare` | 최초 데이터·모델 다운로드와 검증, 합성 입력 GPU smoke |

이미 준비된 현재 서버에서는 `full`이 데이터·가중치를 재사용한다. 새로운 서버에서 캐시가 없다면 먼저 `prepare`로 실행한다. 첫 실제 worker 점검을 작게 하려면 `pilot`으로 변경한다. pilot은 source ID 순으로 부분집합을 고르며, 어떤 품종의 유효 전경 source가 하나도 없으면 중단한다.

```bash
# 별도 설정으로 제출: 상대경로는 항상 experiment/ 기준
sbatch slurm_script/submit.sh configs/server.local.json
# 로그 폴더를 만들고 같은 스크립트를 제출하는 도우미
bash scripts/prepare_server.sh
```

## 본 실험 설정과 비교 방법

[configs/server.json](configs/server.json)의 `experiment`가 실행 조건을 결정한다.

| 설정 | 기본값 |
|---|---|
| 해상도 | 224×224, RGB bicubic·원시 trimap nearest, 정사각형 직접 resize |
| 배경 | source당 독립 쌍 `R=4`, 원본 1개 + 합성 occurrence 8개 |
| seed | 20261211, 20261212, 20261213 |
| 특징 추출 | FP32, batch 128, DataLoader worker 4, 연산 thread 2 |
| head 노름 후보 | 1, 2, 4, 8, 16 |
| 규제 계수 후보 | 0, 0.1, 1, 10, 100 |
| head 최적화 | FP64 L-BFGS, 최대 250 iteration, history 20 |
| 신뢰구간 | 품종별 source bootstrap 1,000회, 95% |

Backbone은 registers 없는 공식 `dinov2_vits14`이며 항상 frozen/eval이다. 마지막 정규화 패치 토큰에서 전경 특징을 집계한다. 원본과 합성 이미지에서 전경·불확실 경계를 보존하고 확실한 배경(label 2)만 교체한다. 14×14 전체에 배경 픽셀이 없는 패치 중 확실한 전경(label 1)이 있는 패치만 면적으로 가중한다. 한 source의 모든 view는 같은 가중치를 쓴다.

| 방법 | 특징과 학습 view | 보고 모집단 |
|---|---|---|
| `cls_original` | CLS, 원본만 학습 | 전체 source |
| `global_original` | 전체 패치 평균, 원본만 학습 | 전체 source |
| `fg_original` | 전경 집계, 원본만 학습 | 공통 유효 전경 source |
| `fg_augmentation` | 전경 집계, 원본+동일한 2R 합성 occurrence | 공통 유효 전경 source |
| `fg_covariance` | 같은 증강 손실 + 학습 배경 쌍 공분산 규제 | 공통 유효 전경 source |
| `fg_rotated` | 같은 증강 손실 + 스펙트럼 보존 회전 공분산 규제 | 공통 유효 전경 source |

모든 head는 클래스 중심화하고 가중치 Frobenius 노름을 고정한다. 검증 점수는 **원본·배경 교체의 품종 평균 정확도 평균**이다. CLS/전역/전경 원본과 증강 기준선은 각각 노름을 고른다. 제안·회전 대조군은 증강 기준선의 노름을 공유하고 같은 검증 grid에서 각자 규제 계수를 고른다. 모든 후보는 같은 seed 초기값에서 새로 최적화한다. 동점은 작은 노름·작은 규제 계수를 우선한다.

선택한 모든 seed의 head 경로·해시를 `artifacts/selection_lock.json`에 저장한 뒤 test 특징을 처음 추출한다. 최적화 목적값·gradient·iteration·상한 도달 여부도 보존한다. iteration 상한 도달은 수렴 성공을 뜻하지 않는다.

정확도·품종 평균 정확도·원본 대비 하락폭·예측 flip을 원본/배경 교체별로 보고한다. 동일 source의 모든 view를 함께 bootstrap하며, seed 통합 시 source별 점수를 먼저 평균한다. 신뢰구간은 선택된 학습 seed를 조건으로 한 source 불확실성이며 seed 간 표준편차는 별도로 남긴다. 전경 방법 간 차이는 같은 source·seed를 짝지어 계산한다. 검증 수치는 설정 선택에 쓰였으므로 최종 성능 판단에는 test를 사용한다.

## 폴더와 분석 결과

```text
experiment/
├── run.py                         # CLI 진입점
├── cvml/                          # 준비·실험·통계·기록·내보내기
├── configs/server.json            # 환경·분할·모델·실험 설정
├── slurm_script/submit.sh         # 상단 자원 설정과 실행 모드
├── slurm_log/                     # Slurm stdout/stderr, Git 제외
├── data/                          # 원본 데이터·분할 manifest, Git 제외
├── cache/                         # Git 제외
│   ├── repositories/, weights/    # 고정 DINO 코드·사전학습 가중치
│   ├── features/<해시>/           # 재개 가능한 특징 배열·진행 상태·checksum
│   └── classifiers/<해시>/        # 완료된 분류기 후보와 최적화 기록
├── runs/<실행ID>/                 # Git 제외
│   ├── run.json, config.json      # 상태·시간·설정
│   ├── code/, code_manifest.json  # 실행 당시 코드 사본·파일 해시
│   ├── environment.json           # Python·패키지·Conda·Slurm 기록
│   ├── console.log, events.jsonl  # 단계·진행 로그
│   ├── artifacts/                 # 분할·출처·유효 전경·donor 계획·공분산·선택 lock
│   └── results/
│       ├── summary.json           # 완료 여부·통합 성능·실험 제한
│       ├── validation_grid.csv    # 후보별 검증 성능·최적화 기록
│       ├── metrics.csv            # seed/방법/분할별 지표와 신뢰구간
│       ├── per_class.csv          # 품종별 성능
│       ├── aggregate_metrics.json # seed 평균·source CI·seed 표준편차
│       ├── paired_comparisons.json
│       └── seed_<seed>/
│           ├── heads/*.npz        # 선택한 weight·bias
│           └── val/, test/        # predictions.csv·per_source.csv
├── tests/                         # 작은 CPU fixture의 회귀 검증
└── exports/                       # Git 추적: 로컬 전달용 tar.gz·SHA256
```

유효 전경 표에는 품종·source별 유효 여부, 사용 패치 수와 전경 면적이 있다. donor 계획은 복원추출 중복을 포함해 각 occurrence를 보존한다. 공분산 파일에는 `C_bg`, `Q`, `Q C_bg Q^T`와 고유값이 있다. 예측 CSV는 원본/source/donor/seed/방법별 예측과 정답 확률·신뢰도·NLL을 포함한다. 모든 정확도 단위는 0~1이다.

**서버 생성물 중 `exports/`만 Git에 포함한다.** 소스·설정·문서는 계속 추적하고 `slurm_log/`, `runs/`, `data/`, `cache/`, `tokens/`는 제외한다. 내보낸 `experiment_*.tar.gz`와 `.sha256`을 커밋·푸시하면 로컬 `git pull --ff-only`로 받을 수 있다. 압축에는 실행별 코드·설정·환경·로그·manifest·지표·예측·선택된 작은 head가 들어간다. 원본 데이터, backbone 가중치, 전체 특징 캐시, Conda 환경은 들어가지 않는다. Slurm 로그는 별도로 가져온다. 준비 작업만 있으면 기존 `preparation_*.tar.gz` 이름을 쓴다.

```bash
# r-self2 활성화 후, 종료된 실행을 수동으로 묶기
python run.py export --all
python run.py export --run-id 실제_실행ID
python run.py list-runs
```

## 데이터·모델 고정과 재실행

Pet 공식 trainval 3,680개를 품종별 약 20% 검증 분할(seed 20261210)로 나눈다. 현재 manifest는 **train 2,944 / val 736 / test 3,669**다. DTD partition 1의 train/val/test는 각각 1,880개이며 donor는 source와 같은 split에서만 뽑는다. donor 종류 라벨은 모델 입력에 넣지 않는다. 모든 이미지 디코딩·RGB/trimap 크기·원시 label 1/2/3·분할 중복과 파일 해시를 확인한다. test 파일의 사전 접근은 무결성 검사에 한정하며 모델 선택에 사용하지 않는다.

DINO 소스 commit은 `e1277af2ba9496fbadf7aec6eba56e8d882d1e35`다. source와 가중치 파일 해시를 재검사한다. 가중치의 최초 관측 SHA256을 보존하며, 별도로 검증한 값은 `expected_weights_sha256`으로 강제할 수 있다. 현재 환경은 Python 3.12, torch 2.14.0+cu130, torchvision 0.29.0+cu130, NumPy 2.3.5, Pillow 13.0.0이다. 설정의 버전과 다르면 중단한다. xFormers·`torch.compile`·런타임 CUDA 빌드는 사용하지 않는다.

특징은 기본 8 batch마다 flush하고 SHA256과 완료 위치를 원자적으로 기록한다. 재제출하면 새 `runs/`를 만들고 동일 코드·입력·설정의 완료 구간과 완료된 head 후보를 재사용한다. 중단된 head 하나는 처음부터 다시 학습한다. checksum 불일치는 자동 삭제하지 않고 오류로 처리한다. 재개는 동일 설정의 수치 기록을 위한 기능이며 test 결과를 본 뒤 설정을 바꾸는 근거가 되지 않는다.

같은 복사본의 동시 실행은 잠금으로 막는다. 실행 중 같은 checkout의 실험 코드를 수정하면 중단하도록 했다. 수정 작업은 별도 checkout에서 한다. SIGTERM/Ctrl+C는 중단 상태를 기록하고 가능한 마지막 특징 batch를 보존한다. SIGKILL·시간 제한은 `running` 기록을 남길 수 있으며 자동 재제출은 하지 않는다. `export --all`은 `running` 기록을 제외한다.

개발 검증은 `r-self2`에서 작은 임시 입력으로 수행한다. `PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s tests`는 결과를 터미널에 출력한다. `scripts/check_local.py`는 별도 기록이 필요할 때 사용하는 도구로 `validation/`에 로그를 남긴다. 검토용 임시 로그·파일·캐시는 검토가 끝나면 삭제한다. CPU fixture 통과는 실제 B200 본 실험의 완료·성능을 뜻하지 않는다.

## 분류기 수렴 점검과 조건부 최종 평가

```bash
mkdir -p slurm_log
sbatch slurm_script/submit_convergence.sh
```

기존 250회 기준 실행 `20261211T041419583389Z_run-experiment_67c385`와 500·1,000회 진단 `20261211T053051266737Z_check-convergence_06848c`를 이어받아 **2,000회·4,000회를 한 차례 추가 점검**한다. 기존 스크립트의 상단 자원은 r-self2, GPU 1장, CPU 8개, 메모리 16G, 시간 상한 1시간이다. `submit.sh`는 원래 250회 기준 실험용으로 유지한다.

분할·3개 seed·배경·특징·노름/규제 grid·초기값·FP64 L-BFGS·허용 오차를 고정한다. train/val 특징 캐시 6개를 SHA256으로 검증하고 읽기 전용으로 재사용한다. Backbone은 불러오지 않으며 캐시가 없거나 달라지면 재추출 없이 중단한다. 공분산·회전 행렬도 기존 값을 사용한다.

새 반복 상한마다 동일 초기값에서 원래 90개 후보를 다시 학습·선택한다. 기존 선택 head 18개의 설정을 고정한 비교도 남긴다. 이전 500·1,000회 기록을 복사해 250→500→1,000→2,000→4,000회 변화를 이어서 볼 수 있다. 이전 예산을 다시 학습하거나 저장된 head에서 warm start하지 않는다. 기준 config는 유지하고 실제 예산은 CLI와 `convergence_plan.json`, `resolved_experiment_<상한>.json`에 저장한다.

자유 방향 벡터를 정규화해 W를 만드는 매개화에서는 벡터 길이에 따라 raw gradient 크기가 달라질 수 있다. 기존 raw gradient와 함께 **클래스 중심화·고정 노름 제약을 반영한 실제 W/b의 projected gradient**를 추가 기록한다. 이 검사는 optimizer·학습 목적을 바꾸지 않는다.

**2,000회와 4,000회에서 선택한 18개 head 모두** 다음 사전 기준을 통과한 경우에만 4,000회 예산과 head를 최종 확정한다.

| 검사 | 통과 조건 |
|---|---|
| 선택 설정 | seed/방법별 노름·규제 계수 동일 |
| 학습 목적값 | 절대 변화 ≤ `1e-7 + 0.001 × 이전 목적값 절댓값` |
| 검증 점수 | 절대 변화 ≤ `0.001` (원본/배경 품종 평균 정확도 평균의 0.1%p) |
| 제약을 반영한 gradient | W 접공간 gradient와 중심화된 bias gradient의 최대 절댓값 ≤ `1e-5` |

이는 고정 허용 오차 아래의 실용적인 안정성 검사이며 전역 최적해의 증명은 아니다. raw gradient의 기존 solver 기준은 `1e-7`로 별도 보고한다. 반복 상한 도달 여부 하나만으로 통과·실패를 정하지 않는다.

통과하면 **전체 seed·6개 방법의 head 18개와 해시를 `final_selection_lock.json`에 먼저 저장**하고, 기존 test 특징 캐시 3개로 최종 재평가한다. train/val만으로 결정한 공통 예산 4,000회를 사용하며 test를 보고 예산·head를 바꾸지 않는다. 하나라도 안정성 검사를 통과하지 못하면 test 평가를 보류하고 `parameterization_termination_review.json`을 남긴다. 추가 반복이나 자동 재제출은 하지 않는다.

| 결과 파일 | 내용 |
|---|---|
| `validation_grid_250/500/1000/2000/4000.csv` | 예산별 전체 후보 결과 |
| `fixed_reference_heads.csv`, `fixed_reference_deltas.csv` | 기존 18개 설정의 목적값·raw gradient·검증 성능과 변화 |
| `selection_history.csv`, `selection_changes.csv`, `candidate_deltas.csv` | 재탐색의 설정 선택·동일 후보 변화 |
| `projected_gradients.csv` | 새 두 예산에서 선택한 head의 제약을 반영한 gradient |
| `finalization_checks.csv`, `artifacts/finalization_decision.json` | head별 사전 기준 통과 여부와 test 진행 결정 |
| `artifacts/final_selection_lock.json` | 통과 시 최종 예산·18개 head 경로·SHA256 |
| `results/final_test/` | 통과 시 최종 지표·짝 비교·품종별/사진별 결과·예측 CSV |
| `parameterization_termination_review.json` | 미통과 시 매개화·종료 조건 점검 기록 |

`objective_delta`는 현재 값에서 이전 값을 뺀 값이다. 같은 노름·규제 계수에서 감소가 개선이며, 설정이 다른 목적값은 직접 비교하지 않는다. 정확도 CSV 단위는 0~1이다. 새 최종 테스트 결과에는 `head_max_iter=4000`과 `result_role=final_test`가 명시된다. **기존 +0.160%p는 250회 실험 수치이며 최종 결과로 옮겨 쓰지 않는다.**

종료 시 최종 test까지 완료하면 `exports/final_evaluation_*.tar.gz`, 안정성 미통과로 진단만 완료하면 `exports/convergence_*.tar.gz`와 각각의 `.sha256`을 만든다. `export --all`이므로 이전 준비·실험 기록도 포함한다. 원본 데이터·DINO 가중치·특징 캐시·토큰은 포함하지 않는다. 기존 run/exports는 덮어쓰지 않는다.

## 저장된 4,000회 head의 평가 전용 작업

```bash
mkdir -p slurm_log
sbatch slurm_script/submit_final_evaluation.sh
```

이 작업은 `20261211T065558576360Z_check-convergence_d7ba36`에 저장된 **4,000회 상한의 선택 head 18개**를 그대로 복사·고정해 6개 방법을 test 평가한다. 분류기 학습·설정 재선택·DINO 로딩·특징 재추출은 수행하지 않는다. r-self2, GPU 1장, CPU 8개, 메모리 16G, 최대 30분이며 기존 test 특징 캐시 3개를 읽기 전용으로 재사용한다.

원래 수렴 판정의 `eligible=false`와 4개 gradient 기준 미달 기록을 변경하지 않는다. 사용자가 이 상태의 평가를 명시적으로 요청했으므로 새 `evaluate-frozen --accept-unresolved-convergence` 경로를 사용한다. 해당 플래그 없이는 미통과 head를 평가할 수 없다. 기존 `check-convergence --finalize-test`의 자동 차단은 그대로 유지한다.

`artifacts/convergence_acceptance.json`에는 사용자 수용·추가 학습 금지·기존 판정 해시·18개 head 해시를 기록한다. `frozen_head_manifest.json`과 `final_selection_lock.json`으로 모든 seed/방법을 test 접근 전에 고정한다. 새 run에는 원래 수렴 진단의 사본과 source 파일 해시도 보존한다. 출력 지표에는 `head_max_iter=4000`, `convergence_status=unresolved_user_accepted`가 명시되며 수렴 완료를 주장하지 않는다.

전체 test 결과는 `results/final_test/`의 통합 지표·짝 비교·품종별/사진별 결과·예측 CSV에 저장한다. 기존 250회 결과와 별도 run이므로 +0.160%p를 새 결과에 재사용하지 않는다.

정성 자료는 `results/qualitative/`에 함께 생성한다.

- 각 seed에서 품종별 유효 전경 source 1개를 source ID 순으로 선택한다.
- 공분산 방법이 맞히고 증강이 틀린 사례와 그 반대 사례를 각각 최대 3개 추가한다. 이 사례들은 사후 정성 예시이며 전체 성능 추정이나 head 선택에 사용하지 않는다.
- 예시마다 원본 입력 PNG, 같은 합성 쌍의 배경 교체 입력 PNG 2개, 원시 trimap PNG, 색상 trimap PNG를 저장한다. 해상도는 실제 모델 입력과 같은 224×224다.
- 정답 품종과 6개 방법의 예측·정답 여부·확률·NLL·donor·head 해시를 `example.json`, 개별/통합 `predictions.csv`에 저장한다.
- 로컬에서 `gallery.html`을 열면 이미지·마스크·정답·예측을 비교할 수 있다. 원시 mask는 1=전경, 2=배경, 3=보존 경계다.

정성 이미지의 원본 Pet/DTD/trimap 파일은 캐시 생성 당시 manifest의 SHA256과 대조한다. 입력이 없거나 달라졌다면 해당 예시는 생성하지 않고 `manifest.json`의 오류 목록에 기록한다. test 캐시 기반 지표는 계속 계산하며, 정성 자료 상태는 `complete` 또는 `partial`로 명시한다.

종료 시 **이번 Slurm job의 setup·doctor·evaluate-frozen 기록만** `exports/final_evaluation_*.tar.gz`와 `.sha256`으로 묶는다. 이전 전체 실행을 중복 포장하지 않으며, 비교에 필요한 수렴 진단·고정 head는 새 run 안에 포함한다. 전체 원본 데이터·DINO 가중치·전체 특징 캐시·토큰은 제외하고, 사용자가 요청한 선택된 정성 이미지 표본만 포함한다.

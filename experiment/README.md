# CVML 실험 — B200 1장 서버 준비

**`experiment/`만 서버로 복사하면 사용할 수 있는 독립 실행 폴더다.** 현재는 기존 Conda 환경 확인, 데이터 검증·분할, DINOv2 준비, GPU forward 점검과 실행 기록 반환을 제공한다. 학습·특징 추출·정확도 평가는 아직 구현하지 않았다. 연구 조건은 [PROTOCOL.md](PROTOCOL.md)에 보존했다.

## 1. 현재 서버에서 실행

기존 Conda **`r-self2`** 환경을 사용한다. 새로운 `.venv`를 만들거나 패키지를 자동 설치·다운그레이드하지 않는다. Python 3.10~3.12가 필요하며 현재 환경은 Python 3.12다. 데이터·모델·결과는 NAS의 이 폴더에 저장한다. 여유 디스크는 20GB 이상을 권장하며 실제 용량은 doctor 기록에서 확인한다.

```bash
conda activate r-self2
cd /home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment
mkdir -p slurm_log
sbatch slurm_script/submit.sh
```

`slurm_script/submit.sh`는 **`#SBATCH` 헤더가 있는 단일 작업스크립트**다. 상단에서 GPU·CPU·메모리·시간·작업 위치·로그 경로를 수정한다. 본문 상단에는 프로젝트 경로와 Conda 경로·환경 이름이 있다. 다른 서버나 위치로 복사했다면 이 경로들을 함께 수정한다.

| 상단 설정 | 초기값 |
|---|---|
| GPU | `--gres=gpu:1` |
| CPU | `--cpus-per-gpu=8` |
| 메모리 | `--mem=16G` |
| 시간 상한 | `--time=04:00:00` |
| QoS | `--qos=own` |

이 한 작업에서 **환경 확인 → CUDA 연산 검사 → 데이터 준비 → 모델 준비 → 합성 입력 forward → 결과 내보내기**를 순서대로 실행한다. 중간 단계가 실패하면 이후 준비·점검 단계는 실행하지 않고 종료된 실행 기록을 내보낸다. GPU 한 장은 준비 작업 전체 시간 동안 할당된다. 시간·메모리는 초기 준비용 상한이며 첫 실행에서 실제 소요량을 확인한 뒤 조정한다.

작업 안에서 `r-self2`를 자동 활성화하므로 제출 셸에서 다른 환경이 사용되더라도 worker의 Python은 `r-self2`다. `--export=NONE`을 명시하고 Slurm이 노출한 GPU를 `cuda:0`으로 사용한다. `CUDA_VISIBLE_DEVICES`는 변경하지 않는다. 현재 코드는 eager PyTorch이며 `torch.compile`이나 런타임 CUDA 빌드를 사용하지 않는다.

표준 출력·오류는 `slurm_log/<job-name>-<job-id>.out`과 `.err`에 남는다. 로그 파일은 스크립트 시작 전에 Slurm이 열기 때문에 **첫 제출 전에 `slurm_log/`를 만들어야 한다.** 서버의 `slurm_log/`, `runs/`, `data/`, `cache/`, `tokens/`는 Git에서 제외한다. 로컬 전달용 `exports/`의 압축 파일과 SHA256 파일은 Git에 포함한다.

```bash
# 서버별 설정 파일로 직접 제출
sbatch slurm_script/submit.sh configs/server.local.json
# 로그 폴더 생성까지 포함하는 기존 도우미
bash scripts/prepare_server.sh
```

`bash scripts/setup_env.sh`는 활성 `r-self2` 환경의 패키지 버전을 검사하고 `pip freeze`를 기록하는 선택적 사전 점검이다. 같은 점검이 배치 작업의 첫 단계에도 포함되며 설치 명령은 실행하지 않는다. 현재 환경과 `configs/server.json`의 `environment`가 다르면 중지한다.

설정 파일의 상대경로는 항상 `experiment/` 기준이다. 로그인 노드에서 배치 스크립트를 `bash`로 직접 실행하면 중단하도록 했다. 같은 복사본에서 준비 작업을 동시에 제출하면 단계별 잠금 때문에 실패할 수 있으므로 중복 제출하지 않는다.

현재는 학습·정확도 평가가 구현되어 있지 않으므로 위 작업으로 얻는 결과는 **서버 준비와 GPU forward 성공 여부**다.

## 2. 폴더 역할

```text
experiment/
├── run.py                   # 어느 현재 디렉토리에서도 실행 가능한 진입점
├── cvml/                    # 준비·검증·기록·내보내기 코드
├── scripts/                 # 환경 확인과 Slurm 제출 도우미
├── slurm_script/submit.sh    # 상단 #SBATCH 설정으로 직접 제출하는 단일 작업스크립트
├── slurm_log/               # Slurm stdout/stderr (Git 제외)
├── configs/server.json      # 경로·분할·모델 설정
├── requirements/            # 고정 패키지 버전
├── tests/                   # 분할·무결성·실패 기록·이동 실행 검증
├── data/                    # 서버에만 보존 (Git 제외)
│   ├── archives/            # 공식 checksum을 검사한 원본 archive
│   ├── datasets/            # Pet, DTD의 실제 파일
│   └── manifests/<해시>/    # 고정 분할 목록·파일 해시·품종별 수
├── cache/                   # 서버에만 보존 (Git 제외)
│   ├── archives/            # commit을 고정한 DINO 소스 archive
│   ├── repositories/        # 해당 commit의 코드
│   └── weights/             # 사전학습 가중치
├── runs/<실행ID>/           # 단계별 설정·코드·환경·로그·결과 (Git 제외)
│   ├── run.json             # 명령·상태·시작/종료 UTC·실제 경과 시간
│   ├── config.json          # 실행 당시 설정 사본
│   ├── code/                # 독립적으로 보존한 코드·문서 사본
│   ├── code_manifest.json   # 위 사본의 SHA256
│   ├── environment.json     # Python·OS·Conda·Slurm job ID·패키지 버전
│   ├── console.log          # 출력·오류·하위 프로세스 로그
│   ├── events.jsonl         # 명령과 단계별 이벤트
│   ├── artifacts/           # 환경 점검·분할 사본·데이터/모델 출처
│   └── results/summary.json # 현재 단계의 준비 결과, 정확도 수치 아님
├── runs/index.csv           # 어느 실행이 무엇을 했는지 한눈에 확인
└── exports/                 # Git 추적: 로컬로 전달할 tar.gz와 SHA256
```

실행 ID는 `UTC시각_명령_무작위ID`다. 재실행은 새 폴더를 생성하므로 이전 성공·실패 로그를 덮어쓰지 않는다. 공유 데이터·모델은 재사용하고, 각 실행은 설정과 사용한 파일의 해시를 보존한다. 분할 manifest는 경로가 상대경로이므로 서버 위치가 바뀌어도 source를 추적할 수 있다.

## 3. 단계별 명령과 성공 기준

다음은 sbatch 내부에서 사용하는 명령이다. 실제 실행은 위 작업스크립트를 sbatch로 제출한다.

```bash
python run.py doctor --require-cuda
python run.py prepare-data
python run.py prepare-model
python run.py smoke-model --device cuda:0
python run.py list-runs
```

| 단계 | 성공 시 남는 근거 | 성공으로 해석할 범위 |
|---|---|---|
| setup | Conda·버전 검사, `artifacts/pip-freeze.txt` | 기존 환경의 버전 확인·기록, 설치 없음 |
| doctor | `artifacts/doctor.json`의 `passed=true`, `cuda_operation_passed=true` | 보이는 첫 GPU에서 실제 행렬 연산 성공 |
| prepare-data | `artifacts/manifests/`, `dataset_sources.json`, `dataset_locations.json` | 공식 목록 수·분할 중복·파일 해시·전체 이미지/trimap 검사 |
| prepare-model | `artifacts/model_provenance.json` | 소스 commit·파일 해시·가중치 출처 보존 |
| smoke-model | `results/summary.json`: `frozen=true`, `eval_mode=true` | FP32 합성 입력의 CLS `[1,384]`, 패치 `[1,256,384]` 확인 |

모든 명령의 `run.json`이 `completed`인지 확인한다. smoke의 시간은 **첫 합성 입력 forward**에 대한 값이며 데이터 처리량·학습 시간·정확도가 아니다. GPU는 Slurm이 노출한 한 장을 그대로 사용한다.

현재 `r-self2`에서 관측한 버전은 PyTorch **2.14.0+cu130 / torchvision 0.29.0+cu130 / CUDA runtime 13.0**, NumPy 2.3.5, Pillow 13.0.0이다. 이 버전을 `configs/server.json`에서 정확히 검사한다. `requirements/base.txt`와 `requirements/torch-cu130.txt`는 해당 버전의 기록이며 setup이 설치에 사용하지 않는다. 실제 B200 드라이버·worker에서의 작동 여부는 doctor와 smoke 성공 기록으로 판단한다. xFormers는 사용하지 않고 DINO의 기본 PyTorch attention을 사용한다.

## 4. 데이터 분할과 검증

[configs/server.json](configs/server.json)에서 기본 분할을 선언한다.

- Pet 공식 `trainval.txt` 3,680개에서 **품종별 약 20%를 검증용**으로 분리한다. seed는 20261210이며 품종마다 반올림한다. 공식 test 3,669개는 유지한다. 클래스 ID는 0~36으로 저장한다.
- DTD 공개 **partition 1**의 train/val/test 목록을 그대로 쓰며 각각 1,880개다. donor 파일명은 저장하지만 종류 라벨을 모델 입력 필드로 넣지 않는다.
- 모든 파일의 SHA256을 보존하고, 기본 `image_validation=all`에서 전체 이미지 디코딩, Pet 이미지/trimap 크기 일치, 원시 mask 값 1/2/3을 검사한다. palette mask를 회색조로 바꿔 label을 손상시키지 않는다.
- manifest는 `pet_train.csv`, `pet_val.csv`, `pet_test.csv`, `dtd_train.csv`, `dtd_val.csv`, `dtd_test.csv`, `classes.json`, `split_spec.json`으로 구성한다. 학습 source와 모든 합성 view는 다음 단계에서도 같은 split을 사용해야 한다.
- 준비 과정에서 test 파일에 접근하는 목적은 무결성·분할 확인이다. 모델 추론·튜닝·정확도 계산은 하지 않는다. 전경 유효 패치와 품종별 제외 수는 다음 파일럿에서 확인한다.

Pet 두 archive와 DTD archive의 MD5는 [torchvision Pet 메타데이터](https://github.com/pytorch/vision/blob/main/torchvision/datasets/oxford_iiit_pet.py), [DTD 메타데이터](https://github.com/pytorch/vision/blob/main/torchvision/datasets/dtd.py)에 공개된 값과 대조한다. 추가로 로컬 SHA256을 기록한다. 경로를 벗어나는 tar 항목·링크·특수 파일은 추출하지 않는다.

이미 서버에 데이터가 있으면 `pet_root`, `dtd_root`를 다음 구조의 경로로 바꾸고 오프라인 명령을 실행할 수 있다. 모든 설정의 상대경로는 **config 파일 위치나 현재 디렉토리가 아닌 `experiment/` 기준**이다. 절대경로도 허용한다.

```text
pet_root/images/*.jpg
pet_root/annotations/trainval.txt
pet_root/annotations/test.txt
pet_root/annotations/trimaps/*.png
dtd_root/images/<texture>/*.jpg
dtd_root/labels/train1.txt   # val1.txt, test1.txt 포함
```

```bash
python run.py --config configs/server.json prepare-data --offline
```

`--offline`은 파일 해시·분할·이미지를 검사하지만, 원본 archive의 공식 checksum 검증을 했다고 기록하지 않는다. `image_validation=none`은 파일 디코딩을 생략하는 진단 옵션이며 `data_integrity_passed=false`로 기록한다. 실험용 준비에는 기본 `all`을 사용한다.

## 5. 모델 출처

공식 [DINOv2 commit e1277af2ba9496fbadf7aec6eba56e8d882d1e35](https://github.com/facebookresearch/dinov2/commit/e1277af2ba9496fbadf7aec6eba56e8d882d1e35)의 `dinov2_vits14`를 사용한다. 모델 크기를 결정하는 소스와 가중치를 모두 고정하며 registers는 없다. 소스 전체의 파일 해시도 비교하므로 캐시 코드가 변경되면 중지한다.

가중치 URL은 공식 공개 서버다. 기본 설정의 가중치 SHA256은 **처음 받은 파일에서 관측한 값**이며 공개된 정답 SHA256과 대조했다는 뜻이 아니다. 다음 실행부터 receipt와 비교하고, 별도로 검증한 값이 있으면 `expected_weights_sha256`에 넣어 강제 대조할 수 있다. 다운로드만 성공한 상태와 실제 forward 성공은 별도로 기록한다.

## 6. 결과를 이 컴퓨터로 가져오기

서버에서 준비를 완료하면 `exports/preparation_*.tar.gz`와 같은 이름의 `.sha256`이 생긴다. 자동 순서가 실패해도 다음 명령으로 실패 로그를 묶을 수 있다.

```bash
python run.py export --all
# 특정 실행만 반환할 경우
python run.py export --run-id 실제_실행ID
```

**`exports/`의 tar.gz와 `.sha256` 두 파일을 Git에 커밋·푸시해 전달한다.** 로컬에서 `git pull --ff-only`하면 이 프로젝트의 `experiment/exports/`로 함께 내려받는다. 원본 `slurm_log/`, `runs/`, `data/`, `cache/`는 서버에 보존하고 Git에 올리지 않는다. 압축 묶음에는 실행별 코드·설정·환경·로그·분할의 사본과 파일별 SHA256이 있으며, 데이터 원본·모델 가중치·Conda 환경 자체는 묶지 않는다. 이 기록을 보고 서버 준비 결과를 검토한 뒤 파일럿을 구현한다. 아직 정확도 결과는 생성되지 않는다. 내보내기는 활성화한 `r-self2`의 Python으로 실행한다. Slurm 자체의 오류를 분석하려면 `slurm_log/`의 해당 job 로그를 별도로 가져온다.

## 7. 실패와 재실행

- 환경 확인 실패: 해당 `runs/*_setup_*/console.log`에서 Conda 경로·패키지 버전을 확인한다. 다른 연구에서 쓰는 `r-self2`의 패키지를 자동 변경하지 않는다. 버전을 바꾸기로 했다면 설정·requirements·실행 기록을 함께 갱신한다.
- 다운로드 중단: 완료되어 checksum 검증을 통과한 파일은 재사용한다. 미완료 `.part` 파일은 다음 실행에서 처음부터 받는다. 전체 archive를 다시 받지 않고 중간 byte부터 이어받는 기능은 없다.
- 기존 파일 checksum 불일치: 자동 삭제하지 않고 중지한다. 해당 파일을 별도 보관한 후 다시 실행한다.
- GPU 오류: `doctor.json`, `error.txt`, `console.log`를 반환한다. CPU 실행으로 CUDA 성공을 대신 기록하지 않는다.
- Ctrl+C는 `interrupted`로 기록한다. 프로세스 강제 종료·서버 재부팅은 `running` 상태를 남길 수 있다. `export --all`은 이 폴더를 제외하고 목록을 출력하므로 필요하면 원본 폴더를 별도로 가져온다. 재실행은 새 ID를 만든다.
- 같은 복사본에서 준비 명령을 동시에 실행하면 잠금으로 중지한다. 종료된 프로세스의 잠금은 OS가 해제한다.

개발 검증은 활성 `r-self2`에서 `python scripts/check_local.py`로 실행한다. 결과와 원본 로그는 `validation/local_checks.json`, `validation/local_tests.log`에 저장된다. 테스트는 임시 디렉토리의 작은 파일·이미지를 사용한다. Pillow가 없는 개발 환경은 이미지 검사 테스트를 생략하며 생략 수를 기록한다. 설치된 서버에서는 이미지 검사도 수행한다. 실제 데이터 다운로드와 GPU 성공 여부는 별도 서버 실행 기록으로 판단한다. 검증만을 위해 생성한 로그·캐시는 검토가 끝나면 삭제한다.

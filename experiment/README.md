# CVML 실험 — 서버 준비

**`experiment/`만 서버로 복사하면 사용할 수 있는 독립 실행 폴더다.** 현재는 환경 설치, 데이터 검증·분할, DINOv2 준비, GPU forward 점검과 실행 기록 반환을 제공한다. 학습·특징 추출·정확도 평가는 아직 구현하지 않았다. 연구 조건은 [PROTOCOL.md](PROTOCOL.md)에 보존했다.

## 1. 서버에서 실행

Linux NVIDIA 서버와 Python 3.10~3.12가 필요하며 **Python 3.11을 권장**한다. 시스템 드라이버는 서버의 기존 설정을 사용한다. 관리자 권한·OpenAI API key·ResearchStudio가 필요하지 않다. `.venv`와 CUDA wheel을 포함해 여유 디스크 20GB 이상을 권장한다. 실제 여유 용량은 doctor 기록에서 확인한다.

서버에서 저장소를 clone한 뒤 다음 명령을 실행한다. 오래 걸리는 다운로드는 서버의 `tmux` 세션 안에서 실행하면 접속이 끊겨도 유지할 수 있다.

```bash
git clone https://github.com/seoharuss/CVML_Final.git
cd CVML_Final/experiment
bash scripts/setup_env.sh python3.11
CUDA_VISIBLE_DEVICES=0 bash scripts/prepare_server.sh
```

`prepare_server.sh`는 **GPU 점검 → 데이터 준비 → 모델 준비 → 합성 입력 forward → 결과 내보내기** 순서로 실행한다. 실패하면 다음 단계로 넘어가지 않는다. 이미 정상 설치·다운로드한 파일은 검증 후 재사용한다. 서버의 GPU 할당 번호에 맞게 `CUDA_VISIBLE_DEVICES`를 설정한다. 스케줄러를 사용한다면 먼저 GPU를 할당받은 세션에서 실행한다.

Python 실행 파일 이름이 다르면 `python3.10` 또는 `python3.12`를 첫 번째 명령의 인자로 지정할 수 있다. 설치 스크립트는 프로젝트의 `.venv`만 사용하며 시스템 Python에 패키지를 설치하지 않는다.

서버마다 경로를 조정하려면 `configs/server.json`을 Git에서 제외된 `configs/server.local.json`으로 복사해 수정하고 `bash scripts/prepare_server.sh configs/server.local.json`으로 실행한다. 코드 갱신은 저장소에서 `git pull --ff-only`를 사용한다. 데이터·모델 캐시·가상환경·실행 결과·로컬 검증 로그는 Git에서 제외하므로 서버에 남아 있다. 결과 전달은 아래 `export` 절차를 사용한다.

## 2. 폴더 역할

```text
experiment/
├── run.py                   # 어느 현재 디렉토리에서도 실행 가능한 진입점
├── cvml/                    # 준비·검증·기록·내보내기 코드
├── scripts/                 # 설치와 준비 순서 실행
├── configs/server.json      # 경로·분할·모델 설정
├── requirements/            # 고정 패키지 버전
├── tests/                   # 분할·무결성·실패 기록·이동 실행 검증
├── data/
│   ├── archives/            # 공식 checksum을 검사한 원본 archive
│   ├── datasets/            # Pet, DTD의 실제 파일
│   └── manifests/<해시>/    # 고정 분할 목록·파일 해시·품종별 수
├── cache/
│   ├── archives/            # commit을 고정한 DINO 소스 archive
│   ├── repositories/        # 해당 commit의 코드
│   └── weights/             # 사전학습 가중치
├── runs/<실행ID>/           # 단계별 설정·코드·환경·로그·결과
│   ├── run.json             # 명령·상태·시작/종료 UTC·실제 경과 시간
│   ├── config.json          # 실행 당시 설정 사본
│   ├── code/                # 독립적으로 보존한 코드·문서 사본
│   ├── code_manifest.json   # 위 사본의 SHA256
│   ├── environment.json     # Python·OS·설치 패키지 버전
│   ├── console.log          # 출력·오류·하위 프로세스 설치 로그
│   ├── events.jsonl         # 명령과 단계별 이벤트
│   ├── artifacts/           # 환경 점검·분할 사본·데이터/모델 출처
│   └── results/summary.json # 현재 단계의 준비 결과, 정확도 수치 아님
├── runs/index.csv           # 어느 실행이 무엇을 했는지 한눈에 확인
└── exports/                 # 로컬로 가져올 tar.gz와 SHA256
```

실행 ID는 `UTC시각_명령_무작위ID`다. 재실행은 새 폴더를 생성하므로 이전 성공·실패 로그를 덮어쓰지 않는다. 공유 데이터·모델은 재사용하고, 각 실행은 설정과 사용한 파일의 해시를 보존한다. 분할 manifest는 경로가 상대경로이므로 서버 위치가 바뀌어도 source를 추적할 수 있다.

## 3. 단계별 명령과 성공 기준

```bash
.venv/bin/python run.py doctor --require-cuda
.venv/bin/python run.py prepare-data
.venv/bin/python run.py prepare-model
.venv/bin/python run.py smoke-model --device cuda:0
.venv/bin/python run.py list-runs
```

| 단계 | 성공 시 남는 근거 | 성공으로 해석할 범위 |
|---|---|---|
| setup | pip 로그, `artifacts/pip-freeze.txt` | 패키지 설치·의존성 검사 |
| doctor | `artifacts/doctor.json`의 `passed=true`, `cuda_operation_passed=true` | 보이는 첫 GPU에서 실제 행렬 연산 성공 |
| prepare-data | `artifacts/manifests/`, `dataset_sources.json`, `dataset_locations.json` | 공식 목록 수·분할 중복·파일 해시·전체 이미지/trimap 검사 |
| prepare-model | `artifacts/model_provenance.json` | 소스 commit·파일 해시·가중치 출처 보존 |
| smoke-model | `results/summary.json`: `frozen=true`, `eval_mode=true` | FP32 합성 입력의 CLS `[1,384]`, 패치 `[1,256,384]` 확인 |

모든 명령의 `run.json`이 `completed`인지 확인한다. smoke의 시간은 **첫 합성 입력 forward**에 대한 값이며 데이터 처리량·학습 시간·정확도가 아니다. 다른 GPU 번호를 노출하면 doctor의 보이는 첫 GPU와 smoke의 `cuda:0`도 그 GPU를 가리킨다.

환경 버전은 PyTorch **2.7.1 / torchvision 0.22.1 / CUDA 12.8 wheel**, NumPy 2.2.6, Pillow 11.3.0으로 고정했다. 최신 버전으로 자동 변경하지 않는다. [PyTorch 공식 설치 조합](https://pytorch.org/get-started/previous-versions/)과 [Blackwell 지원 안내](https://pytorch.org/blog/pytorch-2-7/)에 근거하며, 이 서버 드라이버에서의 실제 작동 여부는 doctor와 smoke가 검증한다. xFormers는 설치하지 않고 DINO의 기본 PyTorch attention을 사용한다.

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
.venv/bin/python run.py --config configs/server.json prepare-data --offline
```

`--offline`은 파일 해시·분할·이미지를 검사하지만, 원본 archive의 공식 checksum 검증을 했다고 기록하지 않는다. `image_validation=none`은 파일 디코딩을 생략하는 진단 옵션이며 `data_integrity_passed=false`로 기록한다. 실험용 준비에는 기본 `all`을 사용한다.

## 5. 모델 출처

공식 [DINOv2 commit e1277af2ba9496fbadf7aec6eba56e8d882d1e35](https://github.com/facebookresearch/dinov2/commit/e1277af2ba9496fbadf7aec6eba56e8d882d1e35)의 `dinov2_vits14`를 사용한다. 모델 크기를 결정하는 소스와 가중치를 모두 고정하며 registers는 없다. 소스 전체의 파일 해시도 비교하므로 캐시 코드가 변경되면 중지한다.

가중치 URL은 공식 공개 서버다. 기본 설정의 가중치 SHA256은 **처음 받은 파일에서 관측한 값**이며 공개된 정답 SHA256과 대조했다는 뜻이 아니다. 다음 실행부터 receipt와 비교하고, 별도로 검증한 값이 있으면 `expected_weights_sha256`에 넣어 강제 대조할 수 있다. 다운로드만 성공한 상태와 실제 forward 성공은 별도로 기록한다.

## 6. 결과를 이 컴퓨터로 가져오기

서버에서 준비를 완료하면 `exports/preparation_*.tar.gz`와 같은 이름의 `.sha256`이 생긴다. 자동 순서가 실패해도 다음 명령으로 실패 로그를 묶을 수 있다.

```bash
.venv/bin/python run.py export --all
# 특정 실행만 반환할 경우
.venv/bin/python run.py export --run-id 실제_실행ID
```

**tar.gz와 `.sha256` 두 파일만 이 프로젝트의 `experiment/exports/`로 가져오면 된다.** 데이터 원본·모델 가중치·`.venv`는 묶지 않는다. 묶음 안에는 실행별 코드·설정·환경·로그·분할 사본과 파일별 SHA256이 있다. 이 기록을 보고 서버 준비 결과를 검토한 뒤 파일럿을 구현한다. 아직 정확도 결과는 생성되지 않는다. 설치 자체가 실패해 `.venv`가 없으면 `python3.11 run.py export --all`로도 로그를 묶을 수 있다.

## 7. 실패와 재실행

- 설치 실패: 해당 `runs/*_setup_*/console.log`를 확인하고 같은 설치 명령을 재실행한다. OS 패키지나 GPU 드라이버를 자동 변경하지 않는다.
- 다운로드 중단: 완료되어 checksum 검증을 통과한 파일은 재사용한다. 미완료 `.part` 파일은 다음 실행에서 처음부터 받는다. 전체 archive를 다시 받지 않고 중간 byte부터 이어받는 기능은 없다.
- 기존 파일 checksum 불일치: 자동 삭제하지 않고 중지한다. 해당 파일을 별도 보관한 후 다시 실행한다.
- GPU 오류: `doctor.json`, `error.txt`, `console.log`를 반환한다. CPU 실행으로 CUDA 성공을 대신 기록하지 않는다.
- Ctrl+C는 `interrupted`로 기록한다. 프로세스 강제 종료·서버 재부팅은 `running` 상태를 남길 수 있다. `export --all`은 이 폴더를 제외하고 목록을 출력하므로 필요하면 원본 폴더를 별도로 가져온다. 재실행은 새 ID를 만든다.
- 같은 복사본에서 준비 명령을 동시에 실행하면 잠금으로 중지한다. 종료된 프로세스의 잠금은 OS가 해제한다.

개발 검증은 `python3 scripts/check_local.py`로 실행한다. 결과와 원본 로그는 `validation/local_checks.json`, `validation/local_tests.log`에 저장된다. 테스트는 임시 디렉토리의 작은 파일·이미지를 사용한다. Pillow가 없는 개발 환경은 이미지 검사 테스트를 생략하며 생략 수를 기록한다. 설치된 서버에서는 이미지 검사도 수행한다. 실제 데이터 다운로드와 GPU 성공 여부는 별도 서버 실행 기록으로 판단한다.

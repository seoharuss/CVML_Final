# 고정 DINO 배경 강건성 실험 규약

환경·데이터·모델 준비와 아래 특징 추출·분류기 학습·평가를 구현했다. 실행 조건은 `configs/server.json`과 실행별 `artifacts/resolved_experiment.json`으로 보존한다. 구현 검증과 실제 전체 데이터 GPU 실험의 성공은 구분한다.

## 연구 질문과 해석 범위

정답 전경을 집계하는 고정 DINO 분류기도 배경을 바꾸면 품종 예측이 흔들리는가? 같은 동물의 배경 쌍에서 구한 특징 변화 공분산을 분류기 규제로 쓰면 동일 데이터 배경 증강보다 유용한가?

조건부 logit 분산 규제와 고정 특징 분류기 적용에는 [CoRe](https://link.springer.com/article/10.1007/s10994-020-05924-1)의 선행연구가 있다. 일반 규제 원리를 새로운 방법으로 주장하지 않는다. Pet/DTD/DINO 조합에서의 효과는 실제 실험 결과로 판단한다. 개선이 없거나 회전 대조군도 같은 개선을 보이면 해당 가설을 지지하지 않는다. 합성 배경의 결과를 자연 배경 변화나 인과적 설명으로 확대하지 않는다.

## 고정 입력과 분할

| 항목 | 설정 |
|---|---|
| Backbone | registers 없는 공식 `dinov2_vits14`, commit `e1277af2ba9496fbadf7aec6eba56e8d882d1e35` |
| Pet | 공식 trainval 3,680 / test 3,669, 37품종 |
| 내부 검증 | 품종별 약 20%, seed 20261210; 현재 train 2,944 / val 736 |
| DTD | 공개 partition 1, train/val/test 각각 1,880 |
| Trimap | 1=전경, 2=배경, 3=불확실 경계; 학습·테스트 모두 정답 주석 사용 |
| 입력 | RGB 224×224 bicubic, trimap nearest, crop 없이 정사각형 직접 resize |
| 정규화 | ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) |
| 실험 seed | 20261211, 20261212, 20261213 |
| 배경 수 | source당 R=4개의 독립 쌍, 원본 1개+합성 8개 |

seed·분할·partition을 결과에 맞춰 바꾸지 않는다. 원본과 모든 합성 occurrence는 같은 source split에 속한다. train에는 train donor, val에는 val donor, test에는 test donor만 쓴다. DTD 종류 라벨은 모델 입력에 사용하지 않는다. 준비 단계의 test 접근은 파일 해시·디코딩·trimap·목록 무결성 검사에 한정한다.

## 합성과 특징 추출

- 전경(label 1)과 불확실 경계(label 3)의 resize 후 픽셀을 그대로 보존하고 label 2만 resize한 donor로 교체한다.
- 14×14 입력 블록 전체가 보존 영역인 패치만 고려한다. 그 패치 안의 확실한 전경 픽셀 수로 가중하고 source 내 총합으로 나눈다. 전경 픽셀이 없는 경계 전용 패치는 가중치 0이다. 원본과 모든 합성 view에 같은 가중치를 사용한다.
- Backbone은 `eval`, gradient 비활성, FP32이며 마지막 정규화 patch token을 사용한다. 전경 집계에 CLS/registers를 섞지 않는다. 비교용 CLS와 전체 패치 평균은 별도로 추출한다.
- source별로 donor 2R개를 독립 복원추출한다. 쌍 내 또는 쌍 간 donor가 같아도 중복 occurrence를 제거하지 않는다. 실제 donor 계획과 source별 유효 패치·전경 면적을 남긴다.
- 전경 면적 합이 0인 source는 모든 전경 방법에서 공통 제외한다. 품종별·source별 제외 수를 기록한다. 어떤 split에서 품종의 유효 source가 0이면 평가·학습을 중단한다. CLS/전역 평균은 전체 모집단에서 따로 보고한다.

유효 학습 source N개의 각 쌍 차이를 `delta_ir = z_i,2r-1 - z_i,2r`로 두고

```text
C_bg = sum_i,r(delta_ir delta_ir^T) / (2 N R)
```

로 계산한다. 차이의 전체 평균을 빼는 표본 공분산으로 바꾸지 않는다. val/test 특징은 공분산 추정에 쓰지 않는다.

## 비교 방법과 최적화

`cls_original`, `global_original`, `fg_original`은 해당 특징의 원본 occurrence만 학습한다. `fg_augmentation`, `fg_covariance`, `fg_rotated`는 같은 유효 source의 원본 1개+합성 2R개를 같은 occurrence 가중치로 학습한다. 중복 donor의 발생 횟수를 유지한다. 모든 source는 같은 occurrence 수를 갖는다.

분류기는 `softmax(Wz+b)`다. W는 클래스 방향으로 중심화하고 Frobenius 노름을 r로 고정한다. b도 클래스 평균을 0으로 맞춘다. 학습 목적은 평균 cross-entropy와 다음 규제다.

```text
lambda * tr(W C_bg W^T) / r^2
```

노름은 중심화한 자유 방향을 정규화하는 매개화로 유지한다. 모든 학습은 FP64 L-BFGS strong-Wolfe, 최대 250 iteration, history 20, gradient tolerance 1e-7, change tolerance 1e-10을 사용한다. 후보마다 같은 seed의 초기값에서 완전히 다시 학습한다. 가장 낮은 학습 목적값의 유효 head를 보존하고 목적값·gradient·iteration·상한 도달 여부를 기록한다. 최대 iteration 도달을 수렴으로 해석하지 않는다.

회전 대조군은 Gaussian QR과 부호 보정으로 독립 회전 Q를 만들고 `Q C_bg Q^T`로 head를 다시 학습한다. 고유값·trace·직교성을 검사하고 Q와 두 공분산을 저장한다. 0 또는 등방성 공분산은 유효한 입력이지만 방향 효과를 구별하는 회전 대조군을 제공하지 못한다.

## 설정 선택과 test 잠금

1. 각 seed에서 train/val 특징만 사용한다. 검증 점수는 원본과 배경 교체의 **품종 평균 정확도 평균**이다.
2. CLS/전역 평균/전경 원본/전경 증강의 lambda=0에서 노름 grid `[1,2,4,8,16]`을 각각 평가한다.
3. 제안·회전 대조군은 전경 증강에서 고른 r을 공유한다. 같은 lambda grid `[0,0.1,1,10,100]`에서 각각 선택한다. 공통 초기값과 동일 증강 손실을 유지한다.
4. 동점은 작은 노름·작은 lambda를 우선한다. 모든 seed의 후보 결과와 선택된 head·해시를 `selection_lock.json`으로 확정한다.
5. **모든 seed가 확정된 뒤** 최종 test 특징을 추출·평가한다. test 결과를 이용해 grid, seed, 분할, 방법을 선택하지 않는다.

pilot은 고정 source ID 순으로 품종별 train 최대 2개·val 최대 1개, 첫 seed, R=1을 쓴다. 노름 첫 2개·lambda 첫 3개·최대 60 iteration·bootstrap 최대 100회를 사용한다. test 모델 추론·평가는 수행하지 않는다. pilot 수치를 최종 성능으로 보고하지 않는다.

## 보고 지표와 불확실성

원본 Top-1, 합성 배경 Top-1, 두 정확도의 차이, 원본 대비 예측 flip 비율과 품종 평균 정확도·하락폭을 보고한다. source별로 합성 occurrence를 먼저 평균한다. 전체 모집단과 공통 전경 모집단을 구분하고 품종별 성능·제외 수를 함께 남긴다. 예측 CSV에는 source·donor·seed·방법·view와 예측/정답 확률/신뢰도/NLL을 남겨 로컬에서 원본/교체 관계를 분석할 수 있게 한다.

95% percentile CI는 품종 내 source 복원추출 1,000회로 계산하며 같은 source의 모든 view를 함께 취급한다. seed 통합은 같은 source의 점수를 먼저 평균하고 source bootstrap을 적용한다. 이 CI는 선택한 학습 seed를 조건으로 한 source 변동성이며 seed별 성능 표준편차는 별도 보고한다. 증강 대비 제안, 증강 대비 회전, 회전 대비 제안은 동일 source·seed의 짝 차이와 CI를 계산한다. val 성능은 선택에 사용된 값이므로 독립 평가 성능으로 해석하지 않는다.

## 실행·재개·반환

B200 1장, r-self2, `sbatch slurm_script/submit.sh`로 실행한다. 실행별 설정·코드·환경·분할·모델 출처·해시를 보존한다. 특징은 완료 위치와 chunk SHA256으로 재개하며 완료된 분류기 후보도 해시 캐시로 재사용한다. 캐시 불일치나 실행 중 코드 변경은 중단한다. 자동 재제출은 하지 않는다.

서버 원본 `runs/`, `data/`, `cache/`, `slurm_log/`, `tokens/`는 Git에서 제외한다. 분석 결과·예측·선택된 head·공분산·코드·설정을 포함한 `exports/experiment_*.tar.gz`와 `.sha256`을 로컬 전달에 사용한다. backbone 가중치와 전체 특징 캐시는 포함하지 않는다. 작업 `331541`에서 B200 본 실험이 완료됐으며, 최종 선택 head 18개 모두 반복 상한에 도달한 점은 별도 수렴 진단으로 확인한다.

## 반복 상한에 대한 수렴 진단

기준 실행 `20261211T041419583389Z_run-experiment_67c385`의 250회 기록과 완료된 500·1,000회 진단을 보존한다. 후속 단계는 같은 초기값에서 2,000회·4,000회를 한 차례 추가 학습한다. 데이터 분할·seed·배경 계획·기존 train/val 특징·공분산·회전 행렬·노름/규제 탐색 범위·선택 규칙·최적화 허용 오차는 유지한다. 특징 캐시는 읽기 전용으로 검증해 재사용하며, 없거나 손상되면 중단한다.

원래 후보 탐색을 반복해 선택 설정의 변화를 기록하는 동시에, 기준 실행에서 선택된 head 18개의 노름·규제 계수를 고정한 비교도 남긴다. 서로 다른 노름·규제 계수의 목적값 차이를 수렴 효과로 해석하지 않는다. 동일 설정의 목적값·gradient·검증 점수와 상한 도달 여부를 함께 검토하며, 반복 상한 도달이나 검증 정확도의 정체만으로 수렴을 확정하지 않는다.

수렴 진단 단계에서는 test 특징·예측·지표를 사용하지 않는다. 추가 반복 수를 test 성능으로 선택하지 않는다. 2,000회와 4,000회에서 선택된 모든 seed/방법의 설정이 같고, 학습 목적값 절대 변화가 `1e-7 + 0.001 × 이전 목적값 절댓값` 이내, 검증 점수 절대 변화가 `0.001` 이내, 제약을 반영한 W/b projected gradient 최대 절댓값이 `1e-5` 이하면 4,000회 head를 최종 확정한다. 기준은 추가 실행 전에 기록하고 결과를 보고 완화하지 않는다.

W gradient를 클래스 방향으로 중심화한 뒤 W의 방사 방향 성분을 제거하고, bias gradient도 중심화한다. 기존 자유 방향 매개변수의 raw gradient와 구분해 기록한다. 이 검사는 실용적 안정성 기준이며 전역 최적해를 보장하지 않는다. raw gradient와 반복 상한 도달만으로 결론내리지 않는다.

모든 head가 통과한 경우에만 전체 18개 head·공통 예산·설정·해시를 잠근 뒤 기존 test 특징 캐시로 6개 방법을 재평가한다. 미통과 시 test를 보류하고 매개화와 종료 조건 점검 자료를 저장하며 자동 예산 확장은 하지 않는다. 최종 결과는 `results/final_test/`와 `exports/final_evaluation_*.tar.gz`로 구분한다. 기존 250회 실험의 +0.160%p를 최종 수치로 재사용하지 않는다.

공식 자료: [DINOv2](https://github.com/facebookresearch/dinov2), [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/).

## 사용자 수용에 따른 저장 head 평가

4,000회 진단은 설정·목적값·검증 성능이 안정됐지만 4개 head의 projected gradient 기준을 통과하지 못했다. 이 `eligible=false` 판정과 기준은 보존한다. 이후 사용자는 저장된 4,000회 선택 head 18개를 추가 학습 없이 평가하도록 명시적으로 요청했다.

별도 `evaluate-frozen --accept-unresolved-convergence` 경로에서만 이 수용을 허용한다. 원래 판정을 통과로 바꾸지 않으며, 수용 기록을 기존 판정·18개 고정 head의 SHA256에 연결한다. 전체 seed·방법의 head를 잠근 뒤 기존 test 특징 캐시만으로 평가한다. 수렴 완료나 전역 최적성을 주장하지 않고 `unresolved_user_accepted` 상태를 지표·메타데이터에 보존한다. 기존 자동 수렴 판정 경로의 차단 조건은 변경하지 않는다.

정성 자료는 모델 해상도의 실제 원본/배경 교체 입력과 원시/색상 trimap, 정답·예측·확률을 포함한다. 품종별 source ID 순 고정 표본과 사후에 명시적으로 표시한 양방향 공분산/증강 불일치 사례를 구분한다. 정성 표본은 모델·예산 선택이나 전체 성능 추정에 사용하지 않는다. 정성 이미지 파일을 생성하기 전에 원본 파일 해시를 확인하며, 캐시와 다른 입력을 대신 제시하지 않는다.

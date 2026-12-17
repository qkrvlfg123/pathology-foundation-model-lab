# SPEC — 실행 전에 정해 둔 목표·데이터·규칙·검증 기준

작성일: 2026-11-22 (분석 코드 실행 전 작성했습니다. 이후 변경은 `DECISIONS.md`에 날짜와 함께 기록합니다)

## 1. 목표

- G1. 자연 사진으로 학습한 모델(ResNet50, ImageNet)과 병리 조직으로 자기지도학습한 파운데이션 모델(Phikon)의 특징이 **다른 환자 집단(외부셋)** 에서 조직 분류에 얼마나 쓸모 있는지 비교합니다.
- G2. 라벨 수를 줄였을 때 두 특징의 성능 감소 폭을 비교합니다(라벨 효율).
- G3. 슬라이드 단위 약한 라벨만으로 종양 패치를 찾아내는 MIL을 모의 실험으로 체험합니다.
- 이 실습은 학습·체험 목적이며, 새 방법 제안이 아닙니다. 결과는 "이 설정에서" 관찰한 값으로만 해석합니다.

## 2. 데이터 출처

| 항목 | 값 |
|---|---|
| 데이터 | MedMNIST v3 PathMNIST, 64×64 버전 `pathmnist_64.npz` |
| URL | https://zenodo.org/records/10519652/files/pathmnist_64.npz |
| 버전 | Zenodo record 10519652, MedMNIST v3.0 (2024-01-16 공개) |
| 라이선스 | CC BY 4.0 (MedMNIST), 원천 데이터 NCT-CRC-HE-100K / CRC-VAL-HE-7K도 CC BY 4.0 |
| 원천 | Kather et al., Zenodo 1214456. NCT-CRC-HE-100K: 86장 슬라이드(NCT 바이오뱅크·UMM 병리 아카이브), CRC-VAL-HE-7K: 환자 50명(NCT-UMM, 별도 환자) |
| 다운로드 날짜 | 2026-11-22 |
| 기대 크기·체크섬 | 1,069,422,170 bytes, Zenodo 공지 md5 `55aa9c1e0525abe5a6b9d8343a507616` |
| SHA256 | 다운로드 후 계산해 `data_audit.json`과 `DECISIONS.md`에 기록, 이후 실행마다 `run_all.py`가 재확인 |

모델 가중치

| 모델 | 출처 | 고정 버전 |
|---|---|---|
| ResNet50 | torchvision `ResNet50_Weights.IMAGENET1K_V2` | torchvision 0.29.2 |
| Phikon | HuggingFace `owkin/phikon` (ungated, Owkin 라이선스 "other": 연구 목적 사용) | revision `057cc0295895c2df3dd7681a89680da6015cbefe` |

## 3. 변수 정의

| 변수 | 정의 | 형식·단위 |
|---|---|---|
| 입력 `X` | H&E 염색 대장 조직 패치. 원본 224×224px(0.5 µm/px, 즉 112×112 µm 영역)를 MedMNIST가 64×64로 축소한 것 | uint8 RGB, (N, 64, 64, 3), 픽셀 1개 ≈ 1.75 µm |
| 라벨 `y` | 조직 클래스 0~8: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM | int, 결측 불허 |
| 분할 `split` | train/val: NCT-CRC-HE-100K 출처, test: CRC-VAL-HE-7K 출처 | MedMNIST 공식 분할 그대로 사용 |
| 모델 입력 | `X`를 224×224로 bilinear 확대 → [0,1] → ImageNet 평균·표준편차 정규화 | float32 |
| 특징 `F` | ResNet50 global average pool 출력 2048차원 / Phikon 마지막 층 CLS 토큰 768차원 | float32 |
| 파생: 밝기 | 픽셀 RGB 평균 | 0~255 |
| 파생: 흰 배경 비율 | R,G,B 모두 > 220인 픽셀 비율 | 0~1 |
| 파생: H·E 농도 | Ruifrok–Johnston 색 분리 행렬로 구한 헤마톡실린·에오신 광학 밀도 평균 | OD 단위 |
| 파생: bag | 패치 64장 묶음. 양성 = TUM 1~6장 포함, 음성 = TUM 0장 | 6장에서만 사용 |

## 4. 규칙

- R1 **분할**: 학습·하이퍼파라미터 선택은 train 출처만 사용합니다. 외부셋(test)은 최종 평가에만 씁니다. val(같은 출처)은 "내부 검증"으로 낙관 편향을 보여주는 용도로만 씁니다.
- R2 **누수 금지**:
  - 표준화(StandardScaler)·PCA는 학습 데이터로만 fit합니다.
  - C 선택은 train 내부 5-fold CV로만 합니다.
  - train과 test 사이에 바이트가 완전히 같은 이미지가 있으면 누수로 보고 제거·기록합니다.
  - MIL의 학습 bag은 train 패치로만, 평가 bag은 test 패치로만 구성합니다.
- R3 **샘플링**: train에서 클래스당 500장, val에서 클래스당 100장을 seed 0으로 비복원 층화 추출합니다. test는 7,180장 전부 사용합니다.
- R4 **seed**: 전역 seed 0(numpy·torch·sklearn random_state). 라벨 효율 반복은 seed 1000+r. MIL bag 생성 seed 42. torch는 `use_deterministic_algorithms(True)`, 스레드 수 16 고정.
- R5 **모델 가중치 고정**: 두 백본 모두 학습하지 않습니다(특징 추출만).

## 5. 검증 기준 (`validate.py`가 assert로 확인)

| ID | 기준 | 통과 조건 |
|---|---|---|
| V1 | 데이터 무결성 | 파일 md5가 Zenodo 값과 일치, SHA256이 기록값과 일치 |
| V2 | 형태 | train 89,996 / val 10,004 / test 7,180장, 각 (64,64,3) uint8 |
| V3 | 결측·라벨 범위 | 라벨 결측 0개, 모든 라벨이 0~8 |
| V4 | 깨진 이미지 | 픽셀 표준편차 < 1(단색·빈 이미지) 개수가 전체의 0.1% 이하 |
| V5 | 누수 | train∪val과 test 사이 바이트 동일 이미지 0개 (있으면 제거 후 0개여야 통과) |
| V6 | 샘플링 | 부분집합의 클래스별 개수가 정확히 500(train), 100(val) |
| V7 | 라벨 분포 차이 기록 | train vs test 클래스 비율 차이(총변동거리)를 기록합니다. 0.15 초과 시 "편향 경고"로 표시하고 FAIL로 보지 않습니다 |
| V8 | sanity 하한 | 외부셋 균형 정확도: 원본 픽셀+PCA ≥ 0.21(무작위 1/9보다 0.1 이상), ResNet50·Phikon 각각 ≥ 0.70 |
| V9 | 셔플 라벨 대조 | 라벨을 섞어 학습한 Phikon 선형 탐침의 외부셋 균형 정확도 ≤ 0.20 (넘으면 누수 의심) |
| V10 | MIL sanity | Phikon MIL 외부 bag AUC ≥ 0.70 |
| V11 | 재실행 일치 | 같은 코드를 처음부터 다시 실행했을 때 부분집합 해시 동일, 특징 재추출 최대 절대 오차 ≤ 1e-4, 핵심 지표(3·4·5·6장 수치) 차이 ≤ 0.005 |

V7은 판정이 아니라 기록 항목. 나머지는 하나라도 FAIL이면 결과를 문서에 쓰기 전에 원인을 찾아 `DECISIONS.md`에 기록합니다.

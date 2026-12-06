# pathology-foundation-model-lab

대장암 H&E 조직 패치(NCT-CRC-HE-100K → CRC-VAL-HE-7K 외부 검증)로 자연 사진 모델(ResNet50)과 병리 파운데이션 모델(Phikon)의 특징을 비교하는 학습용 실습. CPU만으로 돌아간다.


**핵심 결과: 병리 파운데이션 모델(Phikon) 특징이 외부 기관 검증에서 균형 정확도 0.933, ImageNet ResNet50 은 0.876, 원본 픽셀은 0.438. 라벨이 적을수록 차이가 커져 클래스당 1장에서는 0.754 대 0.325 였다.**

학습은 NCT-CRC-HE-100K(클래스당 500장), 검증은 **다른 환자 50명의 CRC-VAL-HE-7K 7,180장**으로 분리했다.

| 실험 | 원본 픽셀 | ResNet50 (ImageNet) | Phikon (병리 FM) |
|---|---|---|---|
| 선형 탐침 내부 검증 | 0.406 | 0.927 | 0.990 |
| **선형 탐침 외부 검증** | 0.438 | **0.876** | **0.933** |
| 클래스당 라벨 1장 (20회 평균) | — | 0.325 | **0.754** |
| 클래스당 라벨 5장 | — | 0.661 | 0.896 |
| k-NN(20) 외부 | — | 0.811 | 0.927 |
| 모의 MIL bag AUC (외부) | — | 0.929 | 0.992 |
| MIL attention 1위가 실제 종양 | — | 85.5% | **98.5%** |

- **같은 출처로 평가하면 5\~6%p 부풀려진다.** 내부 0.990 대 외부 0.933. 환자 단위 외부 검증이 필요한 이유를 수치로 보여 준다.
- **셔플 라벨 대조 최댓값 0.108**(우연 수준 0.111)로 누수 신호가 없다. 성능이 라벨 누수에서 나온 것이 아님을 먼저 확인했다.
- 두 모델 모두 STR↔MUS(암 연관 기질 vs 평활근)를 가장 헷갈렸다. 64px 축소로 사라진 핵·섬유 미세 구조가 원인으로 추정된다.
- 염색 차이가 가장 컸던 DEB 에서 FM 은 0.95\~0.99 를 유지했고, 색에 의존하는 픽셀 모델만 0.19 로 무너졌다.
- 슬라이드 라벨만으로 학습한 MIL 이 종양 패치를 스스로 찾았다.

한 장 요약은 [`SUMMARY.md`](SUMMARY.md), 검증 기준의 PASS/FAIL 과 재실행 일치는
[`results/validation_report.md`](results/validation_report.md) 에 있다.

## 읽는 순서

1. `SPEC.md` — 실행 전에 정한 목표·데이터 정의·규칙·검증 기준
2. `STORY.md` — 단계별 설계 이유·결과·해석·용어 풀이(본문)
3. `DECISIONS.md` — 판단 기록(날짜·근거·대안·영향)
4. `results/validation_report.md` — 검증 기준 PASS/FAIL과 재실행 일치 결과
5. `SUMMARY.md` — 한 장 요약

## 실행

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.lock.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/run_all.py
# 데이터·특징을 프로젝트 밖에 둔 경우: PFM_DATA=<data 폴더> PFM_FEAT=<features 폴더> 를 앞에 붙여 실행함
```

- 데이터(`data/pathmnist_64.npz`, 1.07 GB)가 없으면 Zenodo에서 받고 md5를 확인한다.
- 전체 실행 시간은 이 노트북(CPU 18스레드) 기준 약 1시간 30분이며 대부분 2단계 특징 추출.
- `--skip-repro`를 붙이면 재실행 점검을 건너뛴다.
- 검증 기준이 실제로 무언가를 걸러내는지는 `scripts/validate_selftest.py`로 확인한다(데이터를 읽지 않아 몇 초 걸린다).

## 구성

| 경로 | 내용 |
|---|---|
| `scripts/step0_data_audit.py` | 결측·이상값·중복·편향 점검 |
| `scripts/step1_look_at_data.py` | 층화 추출, 몽타주, 색 비교 |
| `scripts/step2_extract_features.py` | ResNet50·Phikon 특징 추출 |
| `scripts/step3_linear_probe.py` | 선형 탐침, 내부 vs 외부, 셔플 라벨 대조 |
| `scripts/step4_label_efficiency.py` | 라벨 효율 곡선 |
| `scripts/step5_embedding_map.py` | UMAP, 유사 패치 검색, k-NN |
| `scripts/step6_toy_mil.py` | 모의 슬라이드 attention MIL |
| `scripts/repro_check.py`, `scripts/validate.py`, `scripts/run_all.py` | 재실행 점검, 검증, 전체 실행 |
| `scripts/validate_selftest.py` | 검증 기준을 일부러 어긋나게 해 FAIL이 나오는지 확인 |
| `results/`, `figures/` | 실행 결과(JSON)와 그림 |

## 데이터·모델 출처

- PathMNIST(MedMNIST v3, CC BY 4.0), 원천 Kather et al. NCT-CRC-HE-100K / CRC-VAL-HE-7K(CC BY 4.0)
- Phikon(`owkin/phikon`, Owkin 라이선스), ResNet50 ImageNet 가중치(torchvision)

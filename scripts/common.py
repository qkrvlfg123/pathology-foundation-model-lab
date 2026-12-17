"""공통 설정: 경로, 클래스 이름, 그림 폰트.

PathMNIST 라벨 순서는 원본 NCT-CRC-HE 데이터셋의 9개 조직 클래스와 같음.
"""
import os
import random
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# 큰 파일(원본 데이터·추출 특징)은 PFM_DATA·PFM_FEAT 환경변수로 프로젝트 밖에 둘 수 있음(OneDrive 동기화 회피용)
DATA = Path(os.environ["PFM_DATA"]) if os.environ.get("PFM_DATA") else ROOT / "data"
FEAT = Path(os.environ["PFM_FEAT"]) if os.environ.get("PFM_FEAT") else ROOT / "features"
# 재실행 점검(repro_check.py)은 PFM_OUT 환경변수로 결과·그림·부분집합을 다른 폴더에 씀
_OUT = Path(os.environ["PFM_OUT"]) if os.environ.get("PFM_OUT") else None
FIG = (_OUT / "figures") if _OUT else ROOT / "figures"
RES = (_OUT / "results") if _OUT else ROOT / "results"
for p in (DATA, FEAT, FIG, RES):
    p.mkdir(parents=True, exist_ok=True)

RAW_NPZ = DATA / "pathmnist_64.npz"
SUBSET_NPZ = (_OUT / "subset.npz") if _OUT else DATA / "subset.npz"
ZENODO_MD5 = "55aa9c1e0525abe5a6b9d8343a507616"
PHIKON_REVISION = "057cc0295895c2df3dd7681a89680da6015cbefe"
N_THREADS = 16

# (약어, 한글 이름)
CLASSES = [
    ("ADI", "지방"),
    ("BACK", "배경"),
    ("DEB", "괴사 잔해"),
    ("LYM", "림프구"),
    ("MUC", "점액"),
    ("MUS", "평활근"),
    ("NORM", "정상 점막"),
    ("STR", "암 연관 기질"),
    ("TUM", "종양 상피"),
]
ABBR = [c[0] for c in CLASSES]
LABEL_KO = [f"{a}\n{k}" for a, k in CLASSES]
TUM = 8

SEED = 0
N_TRAIN_PER_CLASS = 500  # NCT-CRC-HE-100K에서 클래스당 추출 수
N_VAL_PER_CLASS = 100  # 같은 100K 안의 내부 검증용

MODELS = ["resnet50_imagenet", "phikon"]
MODEL_KO = {"resnet50_imagenet": "ResNet50 (ImageNet)", "phikon": "Phikon (병리 FM)"}



def set_seed(seed=SEED):
    """numpy·random·torch seed와 결정적 연산, 스레드 수를 고정함."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(N_THREADS)
    except ImportError:
        pass


plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic",
                               "Noto Sans CJK KR", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

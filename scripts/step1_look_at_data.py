"""1단계: 데이터 보기.

- 원본 PathMNIST(64px)에서 학습용(100K 출처) 클래스당 500장, 내부 검증용 100장을 층화 추출하고,
  외부 검증셋(CRC-VAL-HE-7K, 7,180장)은 전부 사용함. 단, 0단계에서 train/val과 바이트가 같다고 나온 이미지는 제외함(누수 규칙 R2).
- 클래스별 몽타주와 두 데이터셋 사이의 색 분포 차이를 그림으로 저장함.
"""
import json

import numpy as np

from common import ABBR, CLASSES, FIG, LABEL_KO, N_TRAIN_PER_CLASS, N_VAL_PER_CLASS, RAW_NPZ, RES, ROOT, SEED, SUBSET_NPZ, plt, set_seed
import sys

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def stratified(y, n_per_class, rng):
    idx = []
    for c in range(len(CLASSES)):
        pool = np.where(y == c)[0]
        idx.append(rng.choice(pool, size=min(n_per_class, len(pool)), replace=False))
    return np.sort(np.concatenate(idx))


def main():
    set_seed()
    audit = json.loads((ROOT / "results" / "data_audit.json").read_text(encoding="utf-8"))
    leak = set(audit["duplicates"]["test_leak_indices"])
    assert audit["duplicates"]["test_images_identical_to_train_or_val"] == len(leak), "누수 목록이 잘렸음"
    raw = np.load(RAW_NPZ)
    ytr_all = raw["train_labels"].ravel()
    yva_all = raw["val_labels"].ravel()
    yte_all = raw["test_labels"].ravel()
    counts = {
        "train_full": np.bincount(ytr_all, minlength=9).tolist(),
        "val_full": np.bincount(yva_all, minlength=9).tolist(),
        "test_full(CRC-VAL-HE-7K)": np.bincount(yte_all, minlength=9).tolist(),
    }

    rng = np.random.default_rng(SEED)
    itr = stratified(ytr_all, N_TRAIN_PER_CLASS, rng)
    iva = stratified(yva_all, N_VAL_PER_CLASS, rng)
    Xtr, ytr = raw["train_images"][itr], ytr_all[itr]
    Xva, yva = raw["val_images"][iva], yva_all[iva]
    keep = np.array([i for i in range(len(yte_all)) if i not in leak])
    Xte, yte = raw["test_images"][keep], yte_all[keep]
    np.savez_compressed(SUBSET_NPZ, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte, itr=itr, iva=iva, ite=keep)
    import hashlib
    subset_hash = hashlib.sha256(b"".join(a.tobytes() for a in [itr, iva, keep, Xtr, Xva])).hexdigest()
    print("subset:", Xtr.shape, Xva.shape, Xte.shape)

    # 몽타주: 클래스마다 학습셋 4장 + 외부셋 4장
    k = 4
    fig, axes = plt.subplots(9, 2 * k, figsize=(2 * k * 1.1, 9 * 1.15))
    for c in range(9):
        a = rng.choice(np.where(ytr == c)[0], k, replace=False)
        b = rng.choice(np.where(yte == c)[0], k, replace=False)
        for j, i in enumerate(a):
            axes[c, j].imshow(Xtr[i])
        for j, i in enumerate(b):
            axes[c, k + j].imshow(Xte[i])
        axes[c, 0].set_ylabel(LABEL_KO[c], rotation=0, ha="right", va="center", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_title("학습셋 (NCT-CRC-HE-100K)", loc="left", fontsize=9)
    axes[0, k].set_title("외부셋 (CRC-VAL-HE-7K)", loc="left", fontsize=9)
    fig.suptitle("9개 조직 클래스 예시 (왼쪽 4장 학습셋, 오른쪽 4장 외부셋)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "step1_montage.png")
    plt.close(fig)

    # 색 분포: 클래스별 평균 R,G,B (학습 vs 외부)
    def mean_rgb(X, y):
        return np.array([X[y == c].reshape(-1, 3).mean(0) for c in range(9)])

    m_tr, m_te = mean_rgb(Xtr, ytr), mean_rgb(Xte, yte)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    x = np.arange(9)
    for ch, (ax, name, col) in enumerate(zip(axes, ["R (빨강)", "G (초록)", "B (파랑)"], ["tab:red", "tab:green", "tab:blue"])):
        ax.bar(x - 0.2, m_tr[:, ch], 0.4, color=col, alpha=0.45, label="학습셋")
        ax.bar(x + 0.2, m_te[:, ch], 0.4, color=col, alpha=0.95, label="외부셋")
        ax.set_xticks(x, ABBR, fontsize=8)
        ax.set_title(f"채널 {name} 평균 밝기")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("픽셀 평균 (0–255)")
    fig.tight_layout()
    fig.savefig(FIG / "step1_color_shift.png")
    plt.close(fig)

    out = {
        "counts": counts,
        "subset_sizes": {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte))},
        "subset_class_counts": {"train": np.bincount(ytr, minlength=9).tolist(), "val": np.bincount(yva, minlength=9).tolist(),
                                "test": np.bincount(yte, minlength=9).tolist()},
        "subset_sha256": subset_hash,
        "mean_rgb_train": {a: m_tr[i].round(1).tolist() for i, a in enumerate(ABBR)},
        "mean_rgb_test": {a: m_te[i].round(1).tolist() for i, a in enumerate(ABBR)},
        "mean_abs_rgb_diff_per_class": {a: float(np.abs(m_tr[i] - m_te[i]).mean().round(1)) for i, a in enumerate(ABBR)},
    }
    (RES / "step1_data.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

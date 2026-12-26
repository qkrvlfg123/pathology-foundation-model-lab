"""0단계: 데이터 점검(audit).

분석 전에 데이터가 SPEC에 적은 대로인지 숫자로 확인함.
- 무결성: md5(Zenodo 공지값과 비교), SHA256(기록용)
- 형태·결측: 개수, 크기, dtype, 라벨 결측·범위
- 이상값: 단색·빈 이미지(픽셀 표준편차<1), 극단 밝기(평균<30 또는 >235), 흰 배경 비율
- 중복·누수: 바이트가 완전히 같은 이미지가 train/val과 test 사이에 있는지
- 편향: 클래스 불균형, train vs test 클래스 비율 차이(총변동거리), 밝기·H&E 염색 농도 차이
결과는 results/data_audit.json, 그림은 figures/step0_*.png.
"""
import hashlib
import json

import numpy as np

from common import ABBR, FIG, RAW_NPZ, RES, ZENODO_MD5, plt
import sys

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# Ruifrok & Johnston(2001) H&E-DAB 색 벡터 (skimage rgb_from_hed와 같은 값)
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)


def file_hashes(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def per_image_stats(X, chunk=4096):
    """이미지마다 밝기 평균, 픽셀 표준편차, 흰 픽셀 비율, H·E 광학 밀도 평균."""
    out = {k: [] for k in ["mean", "std", "white_frac", "H", "E"]}
    for i in range(0, len(X), chunk):
        x = X[i : i + chunk].astype(np.float32)
        out["mean"].append(x.mean((1, 2, 3)))
        out["std"].append(x.std((1, 2, 3)))
        out["white_frac"].append((x > 220).all(-1).mean((1, 2)))
        od = -np.log10((x + 1) / 256.0)
        hed = np.clip(od @ HED_FROM_RGB, 0, None)
        out["H"].append(hed[..., 0].mean((1, 2)))
        out["E"].append(hed[..., 1].mean((1, 2)))
    return {k: np.concatenate(v) for k, v in out.items()}


def row_hashes(X):
    return np.array([hashlib.md5(x.tobytes()).hexdigest() for x in X])


def main():
    md5, sha = file_hashes(RAW_NPZ)
    raw = np.load(RAW_NPZ)
    splits = {s: (raw[f"{s}_images"], raw[f"{s}_labels"]) for s in ["train", "val", "test"]}
    audit = {"file": {"md5": md5, "md5_matches_zenodo": md5 == ZENODO_MD5, "sha256": sha, "bytes": RAW_NPZ.stat().st_size}}

    shape = {}
    for s, (X, y) in splits.items():
        y = y.astype(np.float64).ravel()
        shape[s] = {
            "n": int(len(X)),
            "image_shape": list(X.shape[1:]),
            "dtype": str(X.dtype),
            "label_missing": int(np.isnan(y).sum()),
            "label_out_of_range": int(((y < 0) | (y > 8)).sum()),
        }
    audit["shape_and_missing"] = shape

    stats = {s: per_image_stats(X) for s, (X, _) in splits.items()}
    ys = {s: y.ravel().astype(int) for s, (_, y) in splits.items()}
    outl = {}
    for s in splits:
        st = stats[s]
        outl[s] = {
            "constant_images(std<1)": int((st["std"] < 1).sum()),
            "very_dark(mean<30)": int((st["mean"] < 30).sum()),
            "very_bright(mean>235)": int((st["mean"] > 235).sum()),
            "mostly_white(white_frac>0.5)": int((st["white_frac"] > 0.5).sum()),
            "mostly_white_by_class": {ABBR[c]: int(((st["white_frac"] > 0.5) & (ys[s] == c)).sum()) for c in range(9)},
        }
    audit["outliers"] = outl

    # 중복·누수
    h = {s: row_hashes(X) for s, (X, _) in splits.items()}
    trainval = set(h["train"]) | set(h["val"])
    leak_test_idx = [int(i) for i, v in enumerate(h["test"]) if v in trainval]
    _, cnt = np.unique(h["train"], return_counts=True)
    audit["duplicates"] = {
        "test_images_identical_to_train_or_val": len(leak_test_idx),
        "test_leak_indices": leak_test_idx[:50],
        "within_train_duplicate_groups": int((cnt > 1).sum()),
        "within_train_extra_copies": int((cnt - 1).sum()),
    }

    # 편향: 클래스 분포
    dist = {s: (np.bincount(ys[s], minlength=9) / len(ys[s])) for s in splits}
    tvd = 0.5 * np.abs(dist["train"] - dist["test"]).sum()
    audit["class_balance"] = {
        "train_frac": dict(zip(ABBR, dist["train"].round(4).tolist())),
        "test_frac": dict(zip(ABBR, dist["test"].round(4).tolist())),
        "train_max_over_min": round(float(dist["train"].max() / dist["train"].min()), 2),
        "test_max_over_min": round(float(dist["test"].max() / dist["test"].min()), 2),
        "tvd_train_vs_test": round(float(tvd), 4),
        "bias_warning(tvd>0.15)": bool(tvd > 0.15),
    }

    # 편향: 염색·밝기 (클래스별 train vs test)
    stain = {}
    for c in range(9):
        a, b = ys["train"] == c, ys["test"] == c
        stain[ABBR[c]] = {
            "H_train": round(float(stats["train"]["H"][a].mean()), 4),
            "H_test": round(float(stats["test"]["H"][b].mean()), 4),
            "E_train": round(float(stats["train"]["E"][a].mean()), 4),
            "E_test": round(float(stats["test"]["E"][b].mean()), 4),
            "brightness_train": round(float(stats["train"]["mean"][a].mean()), 1),
            "brightness_test": round(float(stats["test"]["mean"][b].mean()), 1),
        }
        # 표준화 평균 차이(Cohen's d) — 단위 없는 차이 크기
        for k in ["H", "E", "mean"]:
            x1, x2 = stats["train"][k][a], stats["test"][k][b]
            sp = np.sqrt((x1.var() + x2.var()) / 2) + 1e-9
            stain[ABBR[c]][f"cohen_d_{k}"] = round(float((x2.mean() - x1.mean()) / sp), 2)
    audit["stain_and_brightness_by_class"] = stain

    (RES / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "stain_and_brightness_by_class"}, ensure_ascii=False, indent=1))

    # 그림: 클래스 분포, H·E 농도 train vs test
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    x = np.arange(9)
    axes[0].bar(x - 0.2, dist["train"], 0.4, label="학습 출처(100K)", color="#9bb7d4")
    axes[0].bar(x + 0.2, dist["test"], 0.4, label="외부셋(7K)", color="#1f4e79")
    axes[0].set_xticks(x, ABBR, fontsize=8)
    axes[0].set_title(f"클래스 비율 (총변동거리 {tvd:.3f})")
    axes[0].legend(fontsize=8)
    for ax, k, name in [(axes[1], "H", "헤마톡실린(핵, 보라)"), (axes[2], "E", "에오신(세포질·기질, 분홍)")]:
        a = [stats["train"][k][ys["train"] == c].mean() for c in range(9)]
        b = [stats["test"][k][ys["test"] == c].mean() for c in range(9)]
        ax.bar(x - 0.2, a, 0.4, label="학습 출처", color="#c9a0dc" if k == "H" else "#f4b6c2")
        ax.bar(x + 0.2, b, 0.4, label="외부셋", color="#6a3d9a" if k == "H" else "#d6336c")
        ax.set_xticks(x, ABBR, fontsize=8)
        ax.set_title(f"{name} 평균 광학 밀도")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "step0_audit_balance_stain.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    for s, col in [("train", "#9bb7d4"), ("test", "#1f4e79")]:
        ax.hist(stats[s]["mean"], bins=80, range=(0, 255), density=True, histtype="step", lw=1.6, color=col,
                label={"train": "학습 출처", "test": "외부셋"}[s])
    ax.axvline(30, ls=":", color="gray")
    ax.axvline(235, ls=":", color="gray")
    ax.set_xlabel("이미지 평균 밝기 (0–255)")
    ax.set_title("이미지별 평균 밝기 분포 (점선 = 극단값 기준)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "step0_audit_brightness.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

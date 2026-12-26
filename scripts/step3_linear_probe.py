"""3단계: 선형 탐침(linear probe).

고정된 특징 위에 로지스틱 회귀 하나만 학습함.
- 학습: 100K 출처 클래스당 500장 (C는 학습셋 안 5-fold CV로만 고름)
- 내부 검증: 같은 100K 출처 클래스당 100장 (같은 환자 슬라이드에서 나왔을 가능성 높음)
- 외부 검증: CRC-VAL-HE-7K 7,180장 (다른 환자 50명, 환자 단위로 분리된 셋)
비교 기준으로 '원본 픽셀 → PCA 256차원' 위에 같은 로지스틱 회귀도 돌림.
"""
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ABBR, FEAT, FIG, MODEL_KO, MODELS, RES, SEED, SUBSET_NPZ, plt, set_seed
import sys

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def load_feats(name):
    if name == "raw_pixels_pca":
        d = np.load(SUBSET_NPZ)
        flat = {s: d[f"X{s}"].reshape(len(d[f"X{s}"]), -1).astype(np.float32) / 255 for s in ["tr", "va", "te"]}
        pca = PCA(256, random_state=SEED).fit(flat["tr"])  # 학습셋으로만 학습
        return {s: pca.transform(v) for s, v in flat.items()}
    return {s: np.load(FEAT / f"{name}_{s}.npy") for s in ["tr", "va", "te"]}


def metrics(y, p):
    return {
        "accuracy": round(accuracy_score(y, p), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y, p), 4),
        "macro_f1": round(f1_score(y, p, average="macro"), 4),
        "per_class_recall": dict(zip(ABBR, np.round(confusion_matrix(y, p, normalize="true").diagonal(), 3).tolist())),
    }


def main():
    set_seed()
    d = np.load(SUBSET_NPZ)
    ytr, yva, yte = d["ytr"], d["yva"], d["yte"]
    names = ["raw_pixels_pca"] + MODELS
    ko = {"raw_pixels_pca": "원본 픽셀+PCA", **MODEL_KO}
    out, cms = {}, {}
    for name in names:
        F = load_feats(name)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        gs = GridSearchCV(pipe, {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]},
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="balanced_accuracy", n_jobs=8)
        gs.fit(F["tr"], ytr)
        pva, pte = gs.predict(F["va"]), gs.predict(F["te"])
        out[name] = {
            "best_C": gs.best_params_["logisticregression__C"],
            "inner_cv_balanced_acc": round(gs.best_score_, 4),
            "internal_val": metrics(yva, pva),
            "external_test": metrics(yte, pte),
        }
        cms[name] = confusion_matrix(yte, pte, normalize="true")
        print(name, out[name]["best_C"], "internal", out[name]["internal_val"]["balanced_accuracy"],
              "external", out[name]["external_test"]["balanced_accuracy"], flush=True)

    # 셔플 라벨 대조(V9): 학습 라벨을 무작위로 섞으면 외부 성능은 우연 수준(약 1/9)이어야 함
    F = load_feats("phikon")
    rng = np.random.default_rng(SEED)
    shuf = []
    for r in range(5):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=out["phikon"]["best_C"], max_iter=3000))
        clf.fit(F["tr"], rng.permutation(ytr))
        shuf.append(balanced_accuracy_score(yte, clf.predict(F["te"])))
    out["shuffled_label_control_phikon"] = {"external_balanced_acc_each": np.round(shuf, 4).tolist(),
                                            "max": round(float(max(shuf)), 4)}
    print("shuffled-label control", out["shuffled_label_control_phikon"], flush=True)

    (RES / "step3_linear_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 막대: 내부 vs 외부
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(names))
    a = [out[n]["internal_val"]["balanced_accuracy"] for n in names]
    b = [out[n]["external_test"]["balanced_accuracy"] for n in names]
    ax.bar(x - 0.2, a, 0.4, label="내부 검증 (같은 출처)", color="#9bb7d4")
    ax.bar(x + 0.2, b, 0.4, label="외부 검증 (다른 환자)", color="#1f4e79")
    for i in range(len(names)):
        ax.text(i - 0.2, a[i] + 0.01, f"{a[i]:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.2, b[i] + 0.01, f"{b[i]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [ko[n] for n in names])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("균형 정확도")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("같은 로지스틱 회귀, 다른 특징: 내부 vs 외부 성능")
    fig.tight_layout()
    fig.savefig(FIG / "step3_internal_vs_external.png")
    plt.close(fig)

    # 혼동행렬
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.6))
    for ax, n in zip(axes, names):
        im = ax.imshow(cms[n], vmin=0, vmax=1, cmap="Blues")
        for i in range(9):
            for j in range(9):
                v = cms[n][i, j]
                if v >= 0.02:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else "black")
        ax.set_xticks(range(9), ABBR, fontsize=7, rotation=45)
        ax.set_yticks(range(9), ABBR, fontsize=7)
        ax.set_xlabel("예측")
        ax.set_ylabel("실제")
        ax.set_title(f"{ko[n]} — 외부셋 (행 기준 비율)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "step3_confusion_external.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

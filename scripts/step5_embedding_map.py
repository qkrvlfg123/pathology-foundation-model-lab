"""5단계: 임베딩 지도(UMAP)와 유사 패치 검색.

- 학습셋 클래스당 150장 + 외부셋 클래스당 150장을 같은 UMAP에 올려,
  (a) 조직 클래스별로 뭉치는지, (b) 데이터셋(병원/시기)별로 갈라지는지 봄.
- 외부셋 패치를 질의로 넣고 학습셋에서 코사인 유사도가 가장 높은 5장을 보여줌.
- k-NN(k=20) 분류 정확도도 같이 계산함(학습 없이 '가까운 이웃 투표'만으로 되는지).
"""
import json

import numpy as np
import umap
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

from common import ABBR, FEAT, FIG, MODEL_KO, MODELS, RES, SUBSET_NPZ, plt, set_seed
import sys

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

PALETTE = ["#e6b800", "#bdbdbd", "#8c564b", "#1f77b4", "#9edae5", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]


def pick(y, n, rng):
    return np.concatenate([rng.choice(np.where(y == c)[0], min(n, (y == c).sum()), replace=False) for c in range(9)])


def main():
    set_seed()
    d = np.load(SUBSET_NPZ)
    ytr, yte = d["ytr"], d["yte"]
    rng = np.random.default_rng(0)
    itr, ite = pick(ytr, 150, rng), pick(yte, 150, rng)
    out = {}

    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    for row, name in enumerate(MODELS):
        Ftr, Fte = np.load(FEAT / f"{name}_tr.npy"), np.load(FEAT / f"{name}_te.npy")
        Z = np.vstack([Ftr[itr], Fte[ite]])
        Z = normalize(Z)
        emb = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=0).fit_transform(Z)
        y = np.concatenate([ytr[itr], yte[ite]])
        dom = np.r_[np.zeros(len(itr)), np.ones(len(ite))]
        ax = axes[row, 0]
        for c in range(9):
            m = y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=5, color=PALETTE[c], label=ABBR[c])
        ax.set_title(f"{MODEL_KO[name]} — 조직 클래스로 색칠")
        ax.legend(markerscale=3, fontsize=7, ncol=3, loc="best")
        ax = axes[row, 1]
        ax.scatter(emb[dom == 0, 0], emb[dom == 0, 1], s=5, color="#9bb7d4", label="학습셋 (100K)")
        ax.scatter(emb[dom == 1, 0], emb[dom == 1, 1], s=5, color="#c0504d", label="외부셋 (7K)", alpha=0.7)
        ax.set_title(f"{MODEL_KO[name]} — 데이터셋으로 색칠")
        ax.legend(markerscale=3, fontsize=8)
        for a in axes[row]:
            a.set_xticks([])
            a.set_yticks([])

        knn = KNeighborsClassifier(20, metric="cosine").fit(Ftr, ytr)
        out[name] = {"knn20_external_balanced_acc": round(balanced_accuracy_score(yte, knn.predict(Fte)), 4)}

        # 같은 클래스 안에서 '도메인 분리 정도': 클래스마다 학습/외부 중심 간 코사인 거리 vs 클래스 내 퍼짐
        # 코사인 거리의 절대값은 모델마다 공간이 달라 직접 비교할 수 없으므로,
        # '같은 클래스의 학습↔외부 중심 거리'를 '학습셋 서로 다른 클래스 중심 간 평균 거리'로 나눈 상대값도 구함.
        Ztr, Zte = normalize(Ftr), normalize(Fte)
        cos_d = lambda a, b: float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        ctr = [Ztr[ytr == c].mean(0) for c in range(9)]
        cte = [Zte[yte == c].mean(0) for c in range(9)]
        gap = [cos_d(ctr[c], cte[c]) for c in range(9)]
        between = np.mean([cos_d(ctr[i], ctr[j]) for i in range(9) for j in range(9) if i < j])
        out[name]["per_class_domain_gap_cosine"] = dict(zip(ABBR, np.round(gap, 4).tolist()))
        out[name]["mean_between_class_distance"] = round(float(between), 4)
        out[name]["relative_domain_gap"] = dict(zip(ABBR, np.round(np.array(gap) / between, 3).tolist()))
        out[name]["relative_domain_gap_mean"] = round(float(np.mean(gap) / between), 3)
        print(name, out[name], flush=True)
    fig.suptitle("UMAP: 같은 패치들을 두 모델의 눈으로 본 지도", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "step5_umap.png")
    plt.close(fig)

    # 유사 패치 검색 (Phikon vs ResNet 같은 질의)
    queries = [int(rng.choice(np.where(yte == c)[0])) for c in [8, 7, 2, 5]]  # TUM, STR, DEB, MUS
    fig, axes = plt.subplots(len(queries) * 2, 6, figsize=(8.5, 1.55 * len(queries) * 2))
    for qi, q in enumerate(queries):
        for mi, name in enumerate(MODELS):
            Ftr, Fte = normalize(np.load(FEAT / f"{name}_tr.npy")), normalize(np.load(FEAT / f"{name}_te.npy"))
            top = np.argsort(-(Ftr @ Fte[q]))[:5]
            r = qi * 2 + mi
            axes[r, 0].imshow(d["Xte"][q])
            axes[r, 0].set_title(f"질의: {ABBR[yte[q]]}", fontsize=7)
            axes[r, 0].set_ylabel(MODEL_KO[name].split(" ")[0], fontsize=7)
            for j, t in enumerate(top):
                axes[r, j + 1].imshow(d["Xtr"][t])
                ok = "O" if ytr[t] == yte[q] else "X"
                axes[r, j + 1].set_title(f"{ABBR[ytr[t]]} {ok}", fontsize=7, color="black" if ok == "O" else "red")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("외부셋 패치(왼쪽) → 학습셋에서 가장 비슷한 5장", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "step5_retrieval.png")
    plt.close(fig)

    (RES / "step5_embedding.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

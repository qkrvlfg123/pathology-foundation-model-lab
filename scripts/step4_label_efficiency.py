"""4단계: 라벨 효율 곡선.

클래스당 라벨을 1, 2, 5, 10, 25, 50, 100, 500장만 줬을 때 외부셋 성능이 어떻게 변하는지 봄.
작은 n은 어떤 장을 뽑느냐에 따라 흔들리므로 seed를 바꿔 여러 번 반복하고 평균±표준편차를 그림.
C는 작은 n에서 내부 CV를 할 수 없으므로 3단계와 같은 방식이 아닌 고정값(C=0.1)을 씀.
표준화는 라벨 없는 학습 출처 전체로 fit함(외부셋은 쓰지 않음).
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from common import FEAT, FIG, MODEL_KO, MODELS, RES, SUBSET_NPZ, plt, set_seed

NS = [1, 2, 5, 10, 25, 50, 100, 500]


def reps(n):
    return 1 if n == 500 else (20 if n <= 10 else 10)


def main():
    set_seed()
    d = np.load(SUBSET_NPZ)
    ytr, yte = d["ytr"], d["yte"]
    out = {}
    for name in MODELS:
        Xtr, Xte = np.load(FEAT / f"{name}_tr.npy"), np.load(FEAT / f"{name}_te.npy")
        # 표준화는 라벨 없이 학습 출처 4,500장 전체로 fit함(라벨은 비싸지만 라벨 없는 이미지는 많다는 현실 설정).
        # 처음에는 라벨 받은 n장으로만 fit했는데, n=2에서 표준편차 추정이 불안정해 n=1보다 성능이 낮아지는
        # 인공적 현상이 생겨 바꿈(DECISIONS D10).
        sc = StandardScaler().fit(Xtr)
        Xte_s = sc.transform(Xte)
        out[name] = {}
        for n in NS:
            scores = []
            for r in range(reps(n)):
                rng = np.random.default_rng(1000 + r)
                idx = np.concatenate([rng.choice(np.where(ytr == c)[0], n, replace=False) for c in range(9)])
                A, B = sc.transform(Xtr[idx]), Xte_s
                clf = LogisticRegression(C=0.1, max_iter=3000).fit(A, ytr[idx])
                scores.append(balanced_accuracy_score(yte, clf.predict(B)))
            out[name][n] = {"mean": round(float(np.mean(scores)), 4), "std": round(float(np.std(scores)), 4), "reps": len(scores)}
            print(name, n, out[name][n], flush=True)

    (RES / "step4_label_efficiency.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, col in zip(MODELS, ["#c0504d", "#1f4e79"]):
        m = np.array([out[name][n]["mean"] for n in NS])
        s = np.array([out[name][n]["std"] for n in NS])
        ax.plot(NS, m, "o-", color=col, label=MODEL_KO[name])
        ax.fill_between(NS, m - s, m + s, color=col, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.axhline(1 / 9, ls=":", color="gray")
    ax.text(1.05, 1 / 9 + 0.01, "무작위 추측 (1/9)", fontsize=8, color="gray")
    ax.set_xlabel("클래스당 라벨 수 (로그 축)")
    ax.set_ylabel("외부셋 균형 정확도")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("클래스당 라벨 수에 따른 외부셋 성능")
    fig.tight_layout()
    fig.savefig(FIG / "step4_label_efficiency.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

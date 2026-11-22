"""6단계: 모의 슬라이드로 해보는 MIL(다중 인스턴스 학습).

진짜 WSI가 없으므로 '가짜 슬라이드(bag)'를 만듦:
- bag 하나 = 패치 64장
- 양성 bag: 종양(TUM) 패치가 1~6장 섞여 있음(나머지는 비종양 조직)
- 음성 bag: 종양 패치 0장
모델에게는 bag 단위 라벨(양성/음성)만 줌. 어느 패치가 종양인지는 알려주지 않음.
학습 bag은 100K 출처 학습셋 특징으로, 평가 bag은 외부셋 특징으로만 만듦.
Gated attention MIL(Ilse et al., 2018)을 고정 특징 위에 학습하고,
(1) bag 분류 AUC, (2) 주의 가중치(attention)가 실제 종양 패치를 가리키는지 확인함.
"""
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from common import ABBR, FEAT, FIG, MODEL_KO, MODELS, RES, SUBSET_NPZ, TUM, plt, set_seed
BAG = 64


def make_bags(y, n_bags, rng):
    tum = np.where(y == TUM)[0]
    non = np.where(y != TUM)[0]
    bags, labels = [], []
    for i in range(n_bags):
        pos = i % 2 == 0
        k = rng.integers(1, 7) if pos else 0
        idx = np.concatenate([rng.choice(tum, k, replace=False), rng.choice(non, BAG - k, replace=False)])
        rng.shuffle(idx)
        bags.append(idx)
        labels.append(int(pos))
    return np.array(bags), np.array(labels)


class GatedAttnMIL(nn.Module):
    def __init__(self, d_in, d_h=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(), nn.Dropout(0.25))
        self.att_v = nn.Linear(d_h, 64)
        self.att_u = nn.Linear(d_h, 64)
        self.att_w = nn.Linear(64, 1)
        self.head = nn.Linear(d_h, 1)

    def forward(self, x):  # x: (n_patch, d_in)
        h = self.proj(x)
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
        a = torch.softmax(a, 0)
        z = (a[:, None] * h).sum(0)
        return self.head(z).squeeze(-1), a


def run(name, d, rng):
    Ftr, Fte = np.load(FEAT / f"{name}_tr.npy"), np.load(FEAT / f"{name}_te.npy")
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    btr, ltr = make_bags(d["ytr"], 400, rng)
    bte, lte = make_bags(d["yte"], 400, rng)
    Ftr_t, Fte_t = torch.tensor(Ftr, dtype=torch.float32), torch.tensor(Fte, dtype=torch.float32)

    model = GatedAttnMIL(Ftr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(15):
        model.train()
        for i in rng.permutation(len(btr)):
            logit, _ = model(Ftr_t[btr[i]])
            loss = lossf(logit, torch.tensor(float(ltr[i])))
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    probs, top1_hit, atts = [], [], []
    with torch.no_grad():
        for i in range(len(bte)):
            logit, a = model(Fte_t[bte[i]])
            probs.append(torch.sigmoid(logit).item())
            a = a.numpy()
            atts.append(a)
            if lte[i] == 1:
                top1_hit.append(d["yte"][bte[i][a.argmax()]] == TUM)
    # 양성 bag에서 종양 패치 vs 비종양 패치의 평균 attention 비
    ratio = []
    for i in np.where(lte == 1)[0]:
        is_t = d["yte"][bte[i]] == TUM
        ratio.append(atts[i][is_t].mean() / atts[i][~is_t].mean())
    # 음성 bag에서 attention이 가장 높은 패치의 조직 종류
    neg_top = [ABBR[d["yte"][bte[i][atts[i].argmax()]]] for i in np.where(lte == 0)[0]]
    res = {
        "bag_auc_external": round(roc_auc_score(lte, probs), 4),
        "positive_bags_top1_attention_is_tumor": round(float(np.mean(top1_hit)), 4),
        "median_attention_ratio_tumor_vs_other": round(float(np.median(ratio)), 2),
        "negative_bags_top_attention_tissue_counts": {k: neg_top.count(k) for k in ABBR if neg_top.count(k)},
    }
    return res, bte, lte, atts, probs


def main():
    d = np.load(SUBSET_NPZ)
    out, keep = {}, {}
    for name in MODELS:
        set_seed()
        torch.set_num_threads(2)  # 작은 행렬 연산이라 스레드가 많으면 오히려 느림(고정값으로 재현성 유지)
        rng = np.random.default_rng(42)
        out[name], *keep[name] = run(name, d, rng)
        print(name, out[name], flush=True)
    (RES / "step6_toy_mil.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 예시: 외부 양성 bag 하나를 8x8 격자로 그리고 attention 상위 패치를 표시 (Phikon)
    bte, lte, atts, probs = keep["phikon"]
    i = int(np.where(lte == 1)[0][3])
    idx, a = bte[i], atts[i]
    order = np.argsort(-a)
    fig, axes = plt.subplots(8, 8, figsize=(8, 8.6))
    for p, ax in enumerate(axes.ravel()):
        ax.imshow(d["Xte"][idx[p]])
        ax.set_xticks([])
        ax.set_yticks([])
        is_t = d["yte"][idx[p]] == TUM
        rank = int(np.where(order == p)[0][0])
        if rank < 5:
            for s in ax.spines.values():
                s.set_edgecolor("red")
                s.set_linewidth(3)
            ax.set_title(f"주의 {rank + 1}위", fontsize=7, color="red")
        if is_t:
            ax.text(2, 10, "TUM", color="yellow", fontsize=7, weight="bold")
    fig.suptitle(f"모의 슬라이드(패치 64장, 실제 종양 {int((d['yte'][idx] == TUM).sum())}장 = 노란 글씨)\n"
                 f"빨간 테두리 = 모델이 가장 주목한 5장, 슬라이드 양성 확률 {probs[i]:.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "step6_mil_attention_example.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(MODELS))
    v1 = [out[m]["bag_auc_external"] for m in MODELS]
    v2 = [out[m]["positive_bags_top1_attention_is_tumor"] for m in MODELS]
    ax.bar(x - 0.2, v1, 0.4, label="슬라이드(bag) 분류 AUC", color="#9bb7d4")
    ax.bar(x + 0.2, v2, 0.4, label="주의 1위 패치가 실제 종양인 비율", color="#1f4e79")
    for i in range(len(MODELS)):
        ax.text(i - 0.2, v1[i] + 0.01, f"{v1[i]:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.2, v2[i] + 0.01, f"{v2[i]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [MODEL_KO[m] for m in MODELS])
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("슬라이드 라벨만으로 학습한 MIL (외부셋 모의 슬라이드)")
    fig.tight_layout()
    fig.savefig(FIG / "step6_mil_summary.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

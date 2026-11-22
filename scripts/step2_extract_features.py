"""2단계: 사전학습 모델로 특징(임베딩) 추출.

- ResNet50 (ImageNet 자연 사진으로 지도학습) → 마지막 풀링층 2048차원
- Phikon (owkin, TCGA 병리 타일로 iBOT 자기지도학습한 ViT-B/16) → CLS 토큰 768차원
두 모델 모두 가중치는 고정(학습 안 함)하고 특징만 뽑아 features/*.npy로 저장함.
64px 패치를 224px로 키워서 넣음(모델 입력 크기가 224라서).
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import FEAT, PHIKON_REVISION, SUBSET_NPZ, set_seed

set_seed()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(x_uint8):
    x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


def load_resnet():
    from torchvision.models import ResNet50_Weights, resnet50

    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Identity()
    return m.eval(), lambda out: out


def load_phikon():
    from transformers import ViTModel

    m = ViTModel.from_pretrained("owkin/phikon", revision=PHIKON_REVISION, add_pooling_layer=False)
    return m.eval(), None


@torch.inference_mode()
def extract(name, X, bs=64):
    if name == "resnet50_imagenet":
        model, _ = load_resnet()
        fwd = lambda t: model(t)
    else:
        model, _ = load_phikon()
        fwd = lambda t: model(pixel_values=t).last_hidden_state[:, 0]
    feats = []
    t0 = time.time()
    for i in range(0, len(X), bs):
        feats.append(fwd(to_tensor(X[i : i + bs])).numpy().astype(np.float32))
        if (i // bs) % 20 == 0:
            print(f"  {name}: {i + bs}/{len(X)}  {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(feats)


def main():
    d = np.load(SUBSET_NPZ)
    for name in ["resnet50_imagenet", "phikon"]:
        for split in ["tr", "va", "te"]:
            out = FEAT / f"{name}_{split}.npy"
            if out.exists():
                continue
            t0 = time.time()
            f = extract(name, d[f"X{split}"])
            np.save(out, f)
            print(f"{name} {split}: {f.shape}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

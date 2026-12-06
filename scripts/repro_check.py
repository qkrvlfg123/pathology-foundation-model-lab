"""재실행 점검(V11).

같은 코드를 처음부터 한 번 더 돌려서 결과가 같은지 확인함.
- 1, 3, 4, 5, 6단계를 results/rerun/ 폴더로 다시 실행함(PFM_OUT 환경변수 사용).
- 2단계(특징 추출)는 전체를 다시 하면 20분 이상 걸리므로, 학습셋 앞 256장을 두 모델로 다시 추출해
  저장된 특징과의 최대 절대 오차를 비교함.
- 두 실행의 JSON에서 숫자 값을 모두 꺼내 최대 차이를 기록함 → results/repro_check.json
"""
import json
import os
import subprocess
import sys

import numpy as np

from common import FEAT, ROOT, SUBSET_NPZ

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 한다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

RERUN = ROOT / "results" / "rerun"
FILES = ["step1_data.json", "step3_linear_probe.json", "step4_label_efficiency.json", "step5_embedding.json", "step6_toy_mil.json"]


def numeric_leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from numeric_leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from numeric_leaves(v, f"{prefix}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, float(obj)


def main():
    env = dict(os.environ, PFM_OUT=str(RERUN))
    for s in ["step1_look_at_data.py", "step3_linear_probe.py", "step4_label_efficiency.py", "step5_embedding_map.py", "step6_toy_mil.py"]:
        print("rerun:", s, flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / s)], check=True, env=env)

    report = {}
    a1 = json.loads((ROOT / "results" / "step1_data.json").read_text(encoding="utf-8"))
    a2 = json.loads((RERUN / "results" / "step1_data.json").read_text(encoding="utf-8"))
    report["subset_sha256_equal"] = a1["subset_sha256"] == a2["subset_sha256"]

    per_file = {}
    for f in FILES:
        r1 = dict(numeric_leaves(json.loads((ROOT / "results" / f).read_text(encoding="utf-8"))))
        r2 = dict(numeric_leaves(json.loads((RERUN / "results" / f).read_text(encoding="utf-8"))))
        keys = sorted(set(r1) & set(r2))
        diffs = {k: abs(r1[k] - r2[k]) for k in keys}
        worst = max(diffs, key=diffs.get) if diffs else None
        per_file[f] = {"n_values": len(keys), "missing_keys": len(set(r1) ^ set(r2)),
                       "max_abs_diff": round(diffs[worst], 6) if worst else 0.0, "worst_key": worst}
    report["metrics"] = per_file

    # 특징 재추출 비교
    sys.path.insert(0, str(ROOT / "scripts"))
    from step2_extract_features import extract

    X = np.load(SUBSET_NPZ)["Xtr"][:256]
    feat = {}
    for name in ["resnet50_imagenet", "phikon"]:
        new = extract(name, X)
        old = np.load(FEAT / f"{name}_tr.npy")[:256]
        feat[name] = {"max_abs_diff": float(np.abs(new - old).max()), "feature_scale(mean_abs)": float(np.abs(old).mean())}
    report["feature_reextraction_256"] = feat
    (ROOT / "results" / "repro_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

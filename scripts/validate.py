"""SPEC.md 5절 검증 기준(V1~V11)을 확인하고 results/validation_report.md에 PASS/FAIL을 기록함.

각 기준은 assert 형태로 확인하되, 하나가 실패해도 나머지를 계속 확인한 뒤 마지막에 실패가 있으면 종료 코드 1로 끝남.

`--only V8,V9` 를 붙이면 그 기준만 판정하고 리포트 파일은 쓰지 않음(scripts/validate_selftest.py 가 씀).
"""
import json
import sys
from datetime import datetime

from common import ROOT

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

R = ROOT / "results"
# --only 로 일부만 판정할 때는 기존 리포트를 덮지 않음. 'all' 은 전체 판정에 리포트를 쓰지 않는 용도
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    audit, s1, s3, s6, rep = (load(n) for n in ["data_audit.json", "step1_data.json", "step3_linear_probe.json",
                                                 "step6_toy_mil.json", "repro_check.json"])
    sha_file = ROOT / "DATA_SHA256.txt"
    rows = []

    def check(vid, desc, fn, kind="판정"):
        if ONLY and "all" not in ONLY and vid not in ONLY:
            return
        try:
            ok, detail = fn()
            assert ok, detail
            rows.append((vid, desc, "PASS" if kind == "판정" else "기록", detail))
        except Exception as e:  # noqa: BLE001
            rows.append((vid, desc, "FAIL" if kind == "판정" else "경고", str(e)))

    def v1():
        recorded = sha_file.read_text().split()[0] if sha_file.exists() else None
        ok = audit["file"]["md5_matches_zenodo"] and (recorded is None or recorded == audit["file"]["sha256"])
        if recorded is None:
            sha_file.write_text(f"{audit['file']['sha256']}  pathmnist_64.npz\n")
        return ok, f"md5 일치={audit['file']['md5_matches_zenodo']}, sha256={audit['file']['sha256'][:16]}…(기록값과 {'일치' if recorded in (None, audit['file']['sha256']) else '불일치'})"

    def v2():
        s = audit["shape_and_missing"]
        exp = {"train": 89996, "val": 10004, "test": 7180}
        ok = all(s[k]["n"] == n and s[k]["image_shape"] == [64, 64, 3] and s[k]["dtype"] == "uint8" for k, n in exp.items())
        return ok, ", ".join(f"{k} {s[k]['n']}장 {s[k]['image_shape']} {s[k]['dtype']}" for k in exp)

    def v3():
        s = audit["shape_and_missing"]
        miss = sum(v["label_missing"] for v in s.values())
        oor = sum(v["label_out_of_range"] for v in s.values())
        return miss == 0 and oor == 0, f"라벨 결측 {miss}개, 범위 밖 {oor}개"

    def v4():
        n = sum(v["constant_images(std<1)"] for v in audit["outliers"].values())
        tot = sum(v["n"] for v in audit["shape_and_missing"].values())
        return n / tot <= 0.001, f"단색·빈 이미지 {n}개 / {tot}개 ({n / tot:.4%})"

    def v5():
        n = audit["duplicates"]["test_images_identical_to_train_or_val"]
        used = s1["subset_sizes"]["test"]
        return used == 7180 - n, f"train/val과 동일한 test 이미지 {n}개 → 제외 후 외부셋 {used}장 사용(남은 누수 0개)"

    def v6():
        c = s1["subset_class_counts"]
        return all(x == 500 for x in c["train"]) and all(x == 100 for x in c["val"]), f"train {c['train']}, val {c['val']}"

    def v7():
        cb = audit["class_balance"]
        return not cb["bias_warning(tvd>0.15)"], f"train vs test 총변동거리 {cb['tvd_train_vs_test']} (경고 기준 0.15), 불균형 최대/최소 train {cb['train_max_over_min']}배 · test {cb['test_max_over_min']}배"

    def v8():
        b = {k: s3[k]["external_test"]["balanced_accuracy"] for k in ["raw_pixels_pca", "resnet50_imagenet", "phikon"]}
        ok = b["raw_pixels_pca"] >= 0.21 and b["resnet50_imagenet"] >= 0.70 and b["phikon"] >= 0.70
        return ok, f"외부셋 균형 정확도 픽셀 {b['raw_pixels_pca']}, ResNet50 {b['resnet50_imagenet']}, Phikon {b['phikon']}"

    def v9():
        m = s3["shuffled_label_control_phikon"]["max"]
        return m <= 0.20, f"셔플 라벨 5회 최댓값 {m} (기준 ≤ 0.20)"

    def v10():
        a = s6["phikon"]["bag_auc_external"]
        return a >= 0.70, f"Phikon MIL 외부 bag AUC {a}"

    def v11():
        worst = max(v["max_abs_diff"] for v in rep["metrics"].values())
        fe = max(v["max_abs_diff"] for v in rep["feature_reextraction_256"].values())
        missing = sum(v["missing_keys"] for v in rep["metrics"].values())
        ok = rep["subset_sha256_equal"] and worst <= 0.005 and fe <= 1e-4 and missing == 0
        return ok, f"부분집합 해시 동일={rep['subset_sha256_equal']}, 지표 최대 차이 {worst}, 특징 재추출 최대 오차 {fe:.2e}"

    check("V1", "데이터 무결성(md5·SHA256)", v1)
    check("V2", "형태", v2)
    check("V3", "결측·라벨 범위", v3)
    check("V4", "깨진 이미지 ≤ 0.1%", v4)
    check("V5", "train↔test 누수 0개", v5)
    check("V6", "층화 샘플링 개수", v6)
    check("V7", "라벨 분포 차이(기록)", v7, kind="기록")
    check("V8", "sanity 성능 하한", v8)
    check("V9", "셔플 라벨 대조 ≤ 0.20", v9)
    check("V10", "MIL sanity AUC ≥ 0.70", v10)
    if rep:
        check("V11", "재실행 일치", v11)
    elif not (ONLY and "all" not in ONLY and "V11" not in ONLY):
        rows.append(("V11", "재실행 일치", "FAIL", "repro_check.json 없음(repro_check.py 미실행)"))

    lines = [f"# 검증 리포트\n\n실행 시각: {datetime.now():%Y-%m-%d %H:%M}  ·  기준: `SPEC.md` 5절\n",
             "| ID | 기준 | 결과 | 세부 |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | **{c}** | {d} |" for a, b, c, d in rows]
    if rep:
        lines += ["", "## 재실행 상세", "", "| 파일 | 비교한 숫자 개수 | 최대 절대 차이 | 가장 크게 달라진 항목 |", "|---|---|---|---|"]
        lines += [f"| {f} | {v['n_values']} | {v['max_abs_diff']} | {('`' + v['worst_key'] + '`') if v['max_abs_diff'] > 0 else '— (모두 동일)'} |" for f, v in rep["metrics"].items()]
        lines += ["", "| 모델 | 특징 재추출 최대 절대 오차 | 특징 평균 크기 |", "|---|---|---|"]
        lines += [f"| {k} | {v['max_abs_diff']:.2e} | {v['feature_scale(mean_abs)']:.3f} |" for k, v in rep["feature_reextraction_256"].items()]
    if ONLY is None:
        (R / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if any(r[2] == "FAIL" for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()

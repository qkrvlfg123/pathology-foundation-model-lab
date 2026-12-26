"""문서 수치 대조의 역방향 시험: 일부러 틀리게 바꾸고 대조가 실패하는지 봅니다.

하는 일: 저장소를 임시 폴더로 복사해 한 군데씩 바꾸고 `check_doc_numbers.py`를 돌려
        **실패해야 할 때 실패하는지** 확인합니다.
필요한 이유: 통과만 확인하면 대조가 아무것도 보고 있지 않아도 모릅니다. 정규식이 느슨해 엉뚱한
        자리를 집는 경우를 이 시험이 잡습니다. 실제로 처음 쓴 정규식 다섯 개가 "클래스당 1장"과
        "클래스당 500장"을 같은 자리로 읽었고, 그것을 이 방식으로 찾았습니다.
규칙: 잡혀야 하는 사례가 잡히지 않으면 종료 코드 1로 끝납니다. 잡히지 않는 것이 맞는 사례는
      근거를 적어 둡니다(결과 파일에 출처가 없는 자리).

    python scripts/check_doc_numbers.py --selftest
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

ROOT = Path(__file__).resolve().parents[1]
# DATA_SHA256.txt 는 validate_selftest.py 가 읽습니다. 빠뜨리면 그 자기시험이 복사본에서
# 실패해 모든 사례가 "잡힘" 으로 보이고, 잡히지 않아야 하는 사례까지 잡힌 것처럼 나옵니다.
COPY = ["README.md", "SUMMARY.md", "SPEC.md", "DATA_SHA256.txt", "scripts", "results"]


def sub(rel, old, new):
    """파일에서 문자열 하나를 바꿉니다. 그 문자열이 정확히 한 번 나와야 합니다."""
    def apply(d):
        f = d / rel
        text = f.read_text(encoding="utf-8")
        n = text.count(old)
        if n != 1:
            raise AssertionError(f"{rel} 에서 '{old[:30]}' 이 {n}번 나옵니다(1번이어야 바꿀 수 있습니다)")
        f.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    return apply


def edit_json(rel, fn):
    def apply(d):
        f = d / rel
        data = json.loads(f.read_text(encoding="utf-8"))
        fn(data)
        f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8", newline="\n")
    return apply


L = "results/step3_linear_probe.json"
E = "results/step4_label_efficiency.json"

# (번호, 무엇을 바꾸는지, 바꾸는 방법, 잡혀야 하는지)
CASES = [
    ("C01", "README 머리글의 FM 외부 성능", sub("README.md", "균형 정확도 0.933", "균형 정확도 0.940"), True),
    ("C02", "결과 파일의 FM 외부 성능",
     edit_json(L, lambda d: d["phikon"]["external_test"].update(balanced_accuracy=0.94)), True),
    ("C03", "결과 파일의 ResNet 외부 성능",
     edit_json(L, lambda d: d["resnet50_imagenet"]["external_test"].update(balanced_accuracy=0.89)), True),
    ("C04", "결과 파일의 픽셀 외부 성능",
     edit_json(L, lambda d: d["raw_pixels_pca"]["external_test"].update(balanced_accuracy=0.45)), True),
    ("C05", "결과 파일의 FM 내부 성능",
     edit_json(L, lambda d: d["phikon"]["internal_val"].update(balanced_accuracy=0.97)), True),
    ("C06", "SUMMARY 의 외부 검증 행만 바꿈(README 와 어긋나게)",
     sub("SUMMARY.md", "| **0.876** | **0.933** |", "| **0.880** | **0.933** |"), True),
    ("C07", "라벨 1장 FM 평균", edit_json(E, lambda d: d["phikon"]["1"].update(mean=0.80)), True),
    ("C08", "라벨 1장 반복 횟수", edit_json(E, lambda d: d["phikon"]["1"].update(reps=10)), True),
    ("C09", "라벨 5장 ResNet 평균", edit_json(E, lambda d: d["resnet50_imagenet"]["5"].update(mean=0.70)), True),
    ("C10", "k-NN 외부 FM",
     edit_json("results/step5_embedding.json",
               lambda d: d["phikon"].update(knn20_external_balanced_acc=0.90)), True),
    ("C11", "상대 도메인 거리",
     edit_json("results/step5_embedding.json",
               lambda d: d["phikon"].update(relative_domain_gap_mean=0.30)), True),
    ("C12", "MIL bag AUC",
     edit_json("results/step6_toy_mil.json", lambda d: d["phikon"].update(bag_auc_external=0.95)), True),
    ("C13", "MIL 1위 적중률",
     edit_json("results/step6_toy_mil.json",
               lambda d: d["phikon"].update(positive_bags_top1_attention_is_tumor=0.90)), True),
    ("C14", "셔플 라벨 대조 최댓값",
     edit_json(L, lambda d: d["shuffled_label_control_phikon"].update(max=0.15)), True),
    ("C15", "STR 재현율(표 행)",
     edit_json(L, lambda d: d["phikon"]["external_test"]["per_class_recall"].update(STR=0.80)), True),
    ("C16", "외부셋 패치 수",
     edit_json("results/step1_data.json", lambda d: d["subset_sizes"].update(test=7000)), True),
    ("C17", "클래스당 학습 장수",
     edit_json("results/step1_data.json", lambda d: d["subset_sizes"].update(train=4000)), True),
    ("C18", "클래스 비율 차이",
     edit_json("results/data_audit.json", lambda d: d["class_balance"].update(tvd_train_vs_test=0.25)), True),
    ("C19", "train↔test 중복 수",
     edit_json("results/data_audit.json",
               lambda d: d["duplicates"].update(test_images_identical_to_train_or_val=3)), True),
    ("C20", "재실행 대조 숫자 수",
     edit_json("results/repro_check.json",
               lambda d: d["metrics"]["step1_data.json"].update(n_values=100)), True),
    ("C21", "재실행 지표 차이를 0 이 아니게",
     edit_json("results/repro_check.json",
               lambda d: d["metrics"]["step3_linear_probe.json"].update(max_abs_diff=0.01)), True),
    ("C22", "재실행 입력 해시 불일치",
     edit_json("results/repro_check.json", lambda d: d.update(subset_sha256_equal=False)), True),
    ("C23", "검증 보고서에서 경고를 PASS 로 바꿈",
     sub("results/validation_report.md", "| V7 | 라벨 분포 차이(기록) | **경고** |",
         "| V7 | 라벨 분포 차이(기록) | **PASS** |"), True),
    ("C24", "내부·외부 간격 주장을 1~2%p 로 바꿈",
     sub("README.md", "5\\~6%p 부풀려집니다", "1\\~2%p 부풀려집니다"), True),
    ("C25", "흐려진 배수 주장을 2.0배로 바꿈", sub("README.md", "약 3.5배 흐린", "약 2.0배 흐린"), True),
    ("C26", "DEB 하한 주장을 0.999 로 올림",
     sub("README.md", "FM 은 0.95\\~0.99 를", "FM 은 0.999\\~0.99 를"), True),
    ("C27", "검증 기준 수(자기시험 결과와 어긋나게)",
     sub("README.md", "기준 11개 전부가", "기준 12개 전부가"), True),
    ("C28", "대조 불가로 선언한 자리의 문장을 바꿈",
     sub("README.md", "224px(12.6 GB)", "224px 는 12.6기가"), True),
    ("C29", "대조 불가로 선언한 값 자체(다른 해상도 용량)",
     sub("README.md", "224px(12.6 GB)", "224px(20.0 GB)"), False),
    # 내려받지 않은 해상도의 용량이라 결과 파일에 없다고 선언한 자리입니다.
    ("C30", "다운로드 속도", sub("README.md", "약 0.5 MB/s", "약 5.0 MB/s"), False),
    # 망 상태에 따라 달라 결과 파일에 적히지 않습니다.
]


def main():
    results = []
    for cid, what, mutate, should in CASES:
        with tempfile.TemporaryDirectory(prefix="pfm-doc-") as tmp:
            d = Path(tmp)
            for rel in COPY:
                src = ROOT / rel
                if src.is_dir():
                    shutil.copytree(src, d / rel)
                else:
                    shutil.copy2(src, d / rel)
            try:
                mutate(d)
            except AssertionError as e:
                results.append((cid, f"{what} — 바꾸지 못함: {e}", False, should))
                continue
            # C27 은 검증 자기시험의 출력을 겨누므로 그 사례만 실제로 돌립니다. 나머지는 빠른
            # 모드로 그 세 자리를 건너뜁니다. 돌리면 사례마다 20초가 더 듭니다.
            env = dict(os.environ)
            if cid != "C27":
                env["PFM_DOC_FAST"] = "1"
            r = subprocess.run([sys.executable, str(d / "scripts/check_doc_numbers.py")],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
            results.append((cid, what, r.returncode != 0, should))

    width = max(len(w) for _, w, _, _ in results) + 2
    print("역방향 시험 — 일부러 바꾸고 문서 수치 대조가 실패하는지 확인\n")
    wrong = 0
    for cid, what, caught, should in results:
        if caught != should:
            wrong += 1
        mark = " " if caught == should else "!"
        note = "" if should else " (잡히지 않는 것이 맞음)"
        print(f"{mark} {cid}  {what:<{width}} {'잡힘' if caught else '안 잡힘'}{note}")

    expected = sum(1 for c in CASES if c[3])
    caught_n = sum(1 for r in results if r[2])
    print(f"\n{len(CASES)}개 중 {caught_n}개를 대조가 잡아냈다(잡혀야 하는 것 {expected}개). 기대와 다른 사례 {wrong}개.")
    if wrong:
        print("기대와 다른 사례가 있습니다. 대조가 보고 있어야 할 것을 놓치고 있습니다. (종료 코드 1)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

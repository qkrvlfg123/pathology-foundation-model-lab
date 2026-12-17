"""검증 도구의 역방향 시험. 기준 문서의 "검증 도구 자체를 검증함" 항목에 해당함.

하는 일
    1. 지표 파일(results/*.json)과 검증 스크립트를 임시 폴더로 복사함
    2. 기준마다 값을 하나씩 일부러 어긋나게 바꿈
    3. 그 임시 폴더에서 validate.py 를 해당 기준만 돌려, 결과가 PASS 에서 FAIL 로 바뀌는지 확인함

바뀌지 않는 항목이 있으면 그 기준은 실제로 아무것도 걸러내지 못하는 것이므로 종료 코드 1로 끝남.
원본 results/ 는 건드리지 않음. 데이터 파일도 읽지 않으므로 몇 초 안에 끝남.

사용법:  PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/validate_selftest.py
"""
import json
import re
import shutil
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

ROOT = Path(__file__).resolve().parents[1]
NEEDED_JSON = ["data_audit.json", "step1_data.json", "step3_linear_probe.json",
               "step4_label_efficiency.json", "step5_embedding.json", "step6_toy_mil.json",
               "repro_check.json"]


# --- 각 기준을 깨뜨리는 방법. (기준 ID, 설명, 바꿀 파일, 바꾸는 함수, 기대 결과) ---
def _set(d, path, value):
    """'a/b[0]' 모양의 경로에 값을 넣음."""
    cur = d
    parts = re.findall(r"[^/\[\]]+", path)
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else cur[p]
    last = parts[-1]
    if last.isdigit():
        cur[int(last)] = value
    else:
        cur[last] = value


CASES = [
    ("V1", "md5 불일치로 바꿈", "data_audit.json", ("file/md5_matches_zenodo", False), "FAIL"),
    ("V2", "train 장수를 1장 줄임", "data_audit.json", ("shape_and_missing/train/n", 89995), "FAIL"),
    ("V3", "라벨 결측을 1개로 바꿈", "data_audit.json", ("shape_and_missing/train/label_missing", 1), "FAIL"),
    ("V4", "단색 이미지를 1000개로 바꿈", "data_audit.json", ("outliers/train/constant_images(std<1)", 1000), "FAIL"),
    ("V5", "train-test 중복을 10개로 바꿈", "data_audit.json",
     ("duplicates/test_images_identical_to_train_or_val", 10), "FAIL"),
    ("V6", "층화 추출 개수를 499로 바꿈", "step1_data.json", ("subset_class_counts/train[0]", 499), "FAIL"),
    ("V7", "라벨 분포 경고를 끔", "data_audit.json", ("class_balance/bias_warning(tvd>0.15)", False), "기록"),
    ("V8", "Phikon 외부 성능을 0.5로 낮춤", "step3_linear_probe.json",
     ("phikon/external_test/balanced_accuracy", 0.5), "FAIL"),
    ("V9", "셔플 라벨 성능을 0.9로 올림", "step3_linear_probe.json",
     ("shuffled_label_control_phikon/max", 0.9), "FAIL"),
    ("V10", "MIL bag AUC 를 0.5로 낮춤", "step6_toy_mil.json", ("phikon/bag_auc_external", 0.5), "FAIL"),
    ("V11", "재실행 지표 차이를 1.0으로 키움", "repro_check.json",
     ("metrics/step3_linear_probe.json/max_abs_diff", 1.0), "FAIL"),
]


def run_validate(tmp, vid):
    """임시 폴더에서 해당 기준만 판정하고, 보고된 결과 문자열을 돌려줌."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, str(tmp / "scripts" / "validate.py"), "--only", vid],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=env)
    m = re.search(r"\|\s*" + vid + r"\s*\|[^|]*\|\s*\*\*(\S+?)\*\*\s*\|", r.stdout)
    return (m.group(1) if m else "결과 없음"), r.stdout + r.stderr


def main():
    tmp = Path(tempfile.mkdtemp(prefix="pfm_selftest_"))
    try:
        (tmp / "scripts").mkdir()
        for p in (ROOT / "scripts").glob("*.py"):
            shutil.copy(p, tmp / "scripts" / p.name)
        (tmp / "results").mkdir()
        for name in NEEDED_JSON:
            shutil.copy(ROOT / "results" / name, tmp / "results" / name)
        shutil.copy(ROOT / "DATA_SHA256.txt", tmp / "DATA_SHA256.txt")
        pristine = {n: (tmp / "results" / n).read_text(encoding="utf-8") for n in NEEDED_JSON}

        # 먼저 바꾸지 않은 상태에서 전부 PASS(V7 은 경고)인지 확인함. 기준선이 틀리면 뒤 결과를 믿을 수 없음
        rows = []
        base, out = run_validate(tmp, "all")
        baseline = dict(re.findall(r"\|\s*(V\d+\w*)\s*\|[^|]*\|\s*\*\*(\S+?)\*\*\s*\|", out))
        bad_baseline = {k: v for k, v in baseline.items() if v not in ("PASS", "경고")}
        if not baseline:
            print("기준선 판정을 읽지 못함:\n" + out)
            return 1

        for vid, desc, fname, (path, value), expect in CASES:
            for n, text in pristine.items():  # 앞 사례의 변경을 되돌림
                (tmp / "results" / n).write_text(text, encoding="utf-8")
            obj = json.loads(pristine[fname])
            _set(obj, path, value)
            (tmp / "results" / fname).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
            got, out = run_validate(tmp, vid)
            rows.append((vid, desc, baseline.get(vid, "?"), expect, got, got == expect))

        width = max(len(d) for _, d, *_ in rows)
        print("검증 도구 역방향 시험 — 값을 일부러 어긋나게 바꿨을 때의 판정\n")
        print(f"{'ID':4s} {'바꾼 내용':{width}s} {'원래':5s} {'기대':5s} {'관측':6s} 결과")
        for vid, desc, was, expect, got, ok in rows:
            print(f"{vid:4s} {desc:{width}s} {was:5s} {expect:5s} {got:6s} {'OK' if ok else '덮이지 않음'}")
        n_bad = sum(not ok for *_, ok in rows)
        print(f"\n{len(rows)}개 중 {len(rows) - n_bad}개가 기대대로 바뀜. 덮이지 않은 기준 {n_bad}개.")
        if bad_baseline:
            print("기준선이 PASS 가 아닌 항목:", bad_baseline)
        return 1 if (n_bad or bad_baseline) else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

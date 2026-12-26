"""문서 수치 대조: README.md와 SUMMARY.md에 적은 숫자를 results/의 결과 파일과 맞춰 봅니다.

하는 일: 항목별로 문서에서 **같은 자리를 뽑아** 실제 값과 비교합니다. 한 수치가 두 문서에
        적혀 있으면 둘 다 뽑아 서로 같은지도 봅니다.
필요한 이유: 두 문서의 수치는 results/*.json 의 값을 글로 옮겨 적은 것입니다. 다시 돌리거나
        단계를 고치고 문서를 그대로 두면 두 곳이 어긋난 채 남고, 사람이 다시 읽어야 발견됩니다.
규칙: 어긋난 자리가 하나라도 있으면 종료 코드 1로 끝납니다. 결과 파일에 출처가 없어 대조할 수 없는
      자리는 UNCHECKABLE 에 **근거를 적어 선언**하고 통과로 세지 않습니다. 근거 없이 건너뛴 자리가
      있으면 종료 코드 2로 끝냅니다.

    python scripts/check_doc_numbers.py
    python scripts/check_doc_numbers.py --selftest   # 일부러 틀리게 바꾸고 이 대조가 실패하는지
"""
import json
import os
import re
import subprocess
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import sys
from pathlib import Path

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass

ROOT = Path(__file__).resolve().parents[1]


def read_text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def read_json(rel):
    return json.loads(read_text(rel))


S1 = read_json("results/step1_data.json")
S3 = read_json("results/step3_linear_probe.json")
S4 = read_json("results/step4_label_efficiency.json")
S5 = read_json("results/step5_embedding.json")
S6 = read_json("results/step6_toy_mil.json")
REPRO = read_json("results/repro_check.json")

RD, SM = "README.md", "SUMMARY.md"
PIX, RN, FM = "raw_pixels_pca", "resnet50_imagenet", "phikon"


def both(pattern, summary_pattern=None):
    """같은 수치가 두 문서에 적혀 있을 때. 문장이 다르면 정규식을 따로 줍니다."""
    return [(RD, pattern), (SM, summary_pattern or pattern)]


def only(doc, pattern):
    return [(doc, pattern)]


def extract(places):
    """문서에서 같은 자리를 뽑습니다. 여러 문서·여러 군데에 적혀 있으면 모두 같아야 합니다."""
    found = []
    for doc, pattern in places:
        hits = re.findall(pattern, read_text(doc))
        if not hits:
            raise LookupError(f"{doc} 에서 이 자리를 찾지 못했습니다: {pattern}")
        for h in hits:
            found.append("|".join(h) if isinstance(h, tuple) else h)
    uniq = sorted(set(found))
    if len(uniq) > 1:
        raise LookupError(f"같은 자리의 값이 문서 안에서 서로 다릅니다: {' / '.join(uniq)}")
    return uniq[0]


def fmt(x, places):
    """사람이 문서에 적는 방식(사사오입)으로 소수 자리를 맞춥니다.

    파이썬 기본 서식은 0.7535 를 0.753 으로 적지만 문서에는 0.754 로 적혀 있습니다.
    자리 올림 규칙이 달라서 생기는 차이를 값이 틀린 것으로 보고하지 않으려고 씁니다.
    """
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def fs(places, *xs):
    """값 여러 개를 사사오입해 `|` 로 이어 붙입니다. 표의 한 행을 한 자리로 견줄 때 씁니다."""
    return "|".join(fmt(x, places) for x in xs)


def probe(model, split="external_test", key="balanced_accuracy"):
    return S3[model][split][key]


SELFTEST_CLAIMS = ("검증 기준 수", "뒤집힌 기준 수", "덮이지 않은 기준 수")
# 이 세 자리는 validate_selftest.py 를 실제로 돌려 읽어 한 번에 20초쯤 걸립니다. 역방향 시험은
# 사례마다 이 대조를 다시 돌리므로, 그 세 자리를 겨누는 사례(C27)만 빼고 빠른 모드로 건너뜁니다.
# 건너뛴 자리는 통과로 세지 않고 "건너뜀" 으로 적습니다.
FAST = bool(os.environ.get("PFM_DOC_FAST"))


@lru_cache(maxsize=1)
def selftest_result():
    """검증 자기시험을 실제로 돌려 몇 개 기준이 뒤집혔는지 읽습니다. 데이터를 읽지 않아 수 초입니다.

    한 번만 돌립니다. 이 값을 보는 자리가 세 개라 캐시하지 않으면 한 번의 대조에서 세 번 돌아갑니다.
    """
    r = subprocess.run([sys.executable, str(ROOT / "scripts/validate_selftest.py")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"(\d+)개 중 (\d+)개가 기대대로 바뀜\. 덮이지 않은 기준 (\d+)개", out)
    if not m:
        raise LookupError("validate_selftest.py 출력에서 기준 수를 읽지 못했습니다")
    return tuple(int(g) for g in m.groups())


def report_kinds():
    """검증 보고서에서 기준 수와 '경고' 로 남은 기준 번호를 읽습니다."""
    rows = re.findall(r"\| V(\d+) \| [^|]+ \| \*\*([^*]+)\*\* \|", read_text("results/validation_report.md"))
    if not rows:
        raise LookupError("검증 보고서에서 기준 줄을 찾지 못했습니다")
    warned = [n for n, kind in rows if kind.strip() == "경고"]
    if len(warned) != 1:
        raise LookupError(f"경고로 남은 기준이 {len(warned)}개입니다(문서는 하나로 적고 있습니다)")
    return f"{max(int(n) for n, _ in rows)}|{warned[0]}"


def selftest_counts():
    """이 대조의 역방향 시험 사례 수를 소스에서 셉니다(서로를 부르지 않도록 실행하지 않습니다)."""
    text = read_text("scripts/check_doc_numbers_selftest.py")
    ids = re.findall(r'\("C\d\d"', text)
    if not ids:
        raise LookupError("역방향 시험에서 사례를 세지 못했습니다")
    return len(ids), len(ids) - len(re.findall(r"\), False\),", text))


# (항목, [(문서, 정규식)], 실제 값) — 실제 값은 문서에 적힌 표기까지 맞춘 문자열.
# 표의 한 행에서 세 모델 값을 함께 뽑습니다. 그러면 README 와 SUMMARY 가 서로 어긋난 것도 걸립니다.
CLAIMS = [
    ("내부 검증 행(픽셀·ResNet·FM)",
     both(r"선형 탐침 내부 검증[^|]*\| (\d+\.\d+) \| (\d+\.\d+) \| (\d+\.\d+) \|"),
     lambda: fs(3, *(probe(m, 'internal_val') for m in (PIX, RN, FM)))),
    ("외부 검증 행(픽셀·ResNet·FM)",
     both(r"선형 탐침 외부 검증[^|]*\| (\d+\.\d+) \| \*\*(\d+\.\d+)\*\* \| \*\*(\d+\.\d+)\*\* \|"),
     lambda: fs(3, *(probe(m) for m in (PIX, RN, FM)))),
    ("머리글의 FM·ResNet·픽셀",
     only(RD, r"균형 정확도 (\d+\.\d+), ImageNet ResNet50 은 (\d+\.\d+), 원본 픽셀은 (\d+\.\d+)"),
     lambda: fs(3, *(probe(m) for m in (FM, RN, PIX)))),
    ("머리글의 라벨 1장 비교", only(RD, r"클래스당 1장에서는 (\d+\.\d+) 대 (\d+\.\d+)"),
     lambda: fs(3, S4[FM]['1']['mean'], S4[RN]['1']['mean'])),
    ("머리글의 내부 대 외부", only(RD, r"내부 (\d+\.\d+) 대 외부 (\d+\.\d+)"),
     lambda: fs(3, probe(FM, 'internal_val'), probe(FM))),
    ("라벨 1장 행", both(r"클래스당 라벨 1장 \((\d+)회 평균\) \| — \| (\d+\.\d+) \| \*?\*?(\d+\.\d+)"),
     lambda: f"{S4[FM]['1']['reps']}|" + fs(3, S4[RN]['1']['mean'], S4[FM]['1']['mean'])),
    ("라벨 5장 행", both(r"클래스당 라벨 5장 \| — \| (\d+\.\d+) \| (\d+\.\d+) \|"),
     lambda: fs(3, S4[RN]['5']['mean'], S4[FM]['5']['mean'])),
    ("k-NN 행", both(r"k-NN\((\d+)\) 외부 \| — \| (\d+\.\d+) \| (\d+\.\d+) \|"),
     lambda: "20|" + fs(3, S5[RN]["knn20_external_balanced_acc"],
                        S5[FM]["knn20_external_balanced_acc"])),
    ("MIL bag AUC 행", both(r"bag AUC \(외부\) \| — \| (\d+\.\d+) \| (\d+\.\d+) \|"),
     lambda: fs(3, S6[RN]['bag_auc_external'], S6[FM]['bag_auc_external'])),
    ("MIL 1위 적중 행", both(r"실제 종양 \| — \| (\d+\.\d+)% \| \*?\*?(\d+\.\d+)%"),
     lambda: fs(1, *(S6[m]['positive_bags_top1_attention_is_tumor'] * 100 for m in (RN, FM)))),
    ("STR·MUS 재현율 행(픽셀·ResNet·FM)",
     only(SM, r"외부 STR / MUS 재현율 \| (\d+\.\d+) / (\d+\.\d+) \| (\d+\.\d+) / (\d+\.\d+) \| (\d+\.\d+) / (\d+\.\d+) \|"),
     lambda: fs(2, *(S3[m]['external_test']['per_class_recall'][c]
                     for m in (PIX, RN, FM) for c in ("STR", "MUS")))),
    ("셔플 라벨 최댓값과 우연 수준",
     both(r"셔플 라벨 대조 최댓값 \*?\*?(\d+\.\d+)\*?\*?\(?우연 수준 (\d+\.\d+)\)?",
          r"셔플 라벨 대조 최댓값 (\d+\.\d+)\(우연 수준 (\d+\.\d+)\)"),
     lambda: fs(3, S3['shuffled_label_control_phikon']['max'], 1 / 9)),
    ("외부셋 패치 수", both(r"CRC-VAL-HE-7K ([\d,]+)장", r"([\d,]+)장 전부"),
     lambda: f"{S1['subset_sizes']['test']:,}"),
    ("클래스당 학습 장수", both(r"클래스당 (\d+)장\)"),
     lambda: str(S1["subset_sizes"]["train"] // len(S1["subset_class_counts"]["train"]))),
    ("상대 도메인 거리", only(SM, r"상대 거리 (\d+\.\d+) vs (\d+\.\d+)"),
     lambda: fs(2, *(S5[m]['relative_domain_gap_mean'] for m in (FM, RN)))),
    ("클래스 비율 차이", only(SM, r"클래스 비율 차이 (\d+\.\d+)"),
     lambda: fmt(read_json('results/data_audit.json')['class_balance']['tvd_train_vs_test'], 3)),
    ("train↔test 중복", only(SM, r"train↔test 중복 (\d+)"),
     lambda: str(read_json("results/data_audit.json")["duplicates"]["test_images_identical_to_train_or_val"])),
    ("재실행 대조 숫자 수", both(r"숫자 (\d+)개와", r"(\d+)개 지표"),
     lambda: str(sum(v["n_values"] for v in REPRO["metrics"].values()))),
    ("재실행 특징 모델 수", only(RD, r"특징 (\d+)개 모델"),
     lambda: str(len(REPRO["feature_reextraction_256"]))),
    ("검증 기준 수", only(RD, r"기준 (\d+)개 전부"), lambda: str(selftest_result()[0])),
    ("뒤집힌 기준 수", only(RD, r"(\d+)개 기준 전부 OK"), lambda: str(selftest_result()[1])),
    ("덮이지 않은 기준 수", only(RD, r"덮이지 않은 기준은 (\d+)개"), lambda: str(selftest_result()[2])),
    ("검증 보고서의 경고 기준", only(SM, r"V1~V(\d+): V(\d+) 경고"), lambda: report_kinds()),
    # 이 대조 자체를 설명하는 수치도 자리로 둡니다. 항목을 늘리고 문서를 안 고치면 어긋나므로.
    ("대조 자리 수", only(RD, r"대조 (\d+)자리"),
     lambda: str(len(CLAIMS) + len(UNCHECKABLE) + len(derived_checks()))),
    ("역방향 사례 수", only(RD, r"역방향 (\d+)가지"), lambda: str(selftest_counts()[0])),
    ("역방향 검출 수", only(RD, r"(\d+)가지 중 (\d+)가지가 잡히고"),
     lambda: "{}|{}".format(*selftest_counts())),
]

# 결과 파일에 출처가 없어 대조할 수 없는 자리. 통과로 세지 않습니다.
UNCHECKABLE = [
    ("다른 해상도의 용량", only(RD, r"224px\((\d+\.\d+) GB\)"),
     "검토만 하고 내려받지 않은 다른 해상도의 용량입니다. MedMNIST 배포 페이지에 적힌 값이고 "
     "이 저장소의 결과 파일에는 없습니다."),
    ("다운로드 속도", only(RD, r"약 (\d+\.\d+) MB/s"),
     "내려받을 때 한 번 재 본 값이고 망 상태에 따라 달라 결과 파일에 적히지 않습니다."),
    ("FM 의 DEB 유지 범위 상한", only(RD, r"FM 은 \d+\.\d+\\~(\d+\.\d+) 를 유지했고"),
     "범위의 두 끝이 어느 측정값인지 문서에 적혀 있지 않아 자리를 특정할 수 없습니다. "
     "선형 탐침 기준으로는 내부 0.98·외부 0.994 이고, 아래 파생 확인에서 하한만 견줍니다."),
]


def derived_checks():
    """문서가 적은 '얼마나 차이 난다' 식의 주장을 산출물로 다시 계산해 봅니다."""
    out = []

    # "같은 출처로 평가하면 5~6%p 부풀려집니다" - 내부와 외부의 차이를 실제로 셉니다
    try:
        lo, hi = extract(only(RD, r"(\d+)\\~(\d+)%p 부풀려")).split("|")
        gap = (probe(FM, "internal_val") - probe(FM)) * 100
        out.append(("내부·외부 간격이 적은 범위 안",
                    f"{gap:.1f}%p (문서 {lo}~{hi}%p)", float(lo) <= gap <= float(hi) + 1))
    except LookupError as e:
        out.append(("내부·외부 간격", str(e), False))

    # "원 해상도보다 약 3.5배 흐리다" — 224/64 로 나오는 값인지 셉니다
    try:
        written = float(extract(only(RD, r"약 (\d+\.\d+)배 흐린")))
        native = float(extract(only(RD, r"(\d+)×\d+")))
        used = float(extract(only(RD, r"MedMNIST (\d+)px 판")))
        out.append(("흐려진 배수가 해상도 비와 맞음",
                    f"{native}/{used} = {native / used:.2f} (문서 {written})",
                    abs(native / used - written) < 0.05))
    except LookupError as e:
        out.append(("흐려진 배수", str(e), False))

    # "FM 은 DEB 에서 0.95~0.99 를 유지했다" — 하한만 견줍니다(상한은 어느 값인지 불명)
    try:
        lo = float(extract(only(RD, r"FM 은 (\d+\.\d+)\\~\d+\.\d+ 를 유지했고")))
        deb = [S3[FM][s]["per_class_recall"]["DEB"] for s in ("internal_val", "external_test")]
        out.append(("FM 의 DEB 가 적은 하한 이상",
                    f"내부 {deb[0]}, 외부 {deb[1]} (문서 하한 {lo})", min(deb) >= lo))
    except LookupError as e:
        out.append(("FM 의 DEB 하한", str(e), False))

    # 재실행 일치: 모든 지표의 차이가 0 이고 입력 해시가 같은지
    diffs = [v["max_abs_diff"] for v in REPRO["metrics"].values()]
    feats = [v["max_abs_diff"] for v in REPRO["feature_reextraction_256"].values()]
    out.append(("재실행 차이가 모두 0 이고 입력 해시 일치",
                f"지표 최대 {max(diffs)}, 특징 최대 {max(feats)}, sha256 {REPRO['subset_sha256_equal']}",
                max(diffs) == 0 and max(feats) == 0 and REPRO["subset_sha256_equal"]))
    return out


def run():
    rows = []
    for name, places, actual in CLAIMS:
        if FAST and name in SELFTEST_CLAIMS:
            rows.append((name, "건너뜀", "빠른 모드 (PFM_DOC_FAST) — validate_selftest.py 를 돌리지 않았습니다"))
            continue
        try:
            written, real = extract(places), actual()
            rows.append((name, "통과" if written == real else "어긋남", f"문서 {written} / 실제 {real}"))
        except Exception as e:  # 자리를 못 찾은 것도 어긋남으로 셉니다(문장이 바뀐 것이므로)
            rows.append((name, "어긋남", str(e)))
    for name, places, reason in UNCHECKABLE:
        try:
            written = extract(places)
            if not (reason or "").strip():
                rows.append((name, "미선언", f"문서 {written} — 대조할 수 없는 근거가 적혀 있지 않습니다"))
            else:
                rows.append((name, "대조 불가", f"문서 {written} — {reason}"))
        except Exception as e:
            rows.append((name, "어긋남", str(e)))
    for name, observed, ok in derived_checks():
        rows.append((name, "통과" if ok else "어긋남", observed))

    width = max(len(n) for n, _, _ in rows) + 2
    print("문서 수치 대조 (README.md, SUMMARY.md)")
    for name, mark, detail in rows:
        print(f"  {mark:<6} {name:<{width}} {detail}")
    bad = [r for r in rows if r[1] == "어긋남"]
    pend = [r for r in rows if r[1] == "대조 불가"]
    undecl = [r for r in rows if r[1] == "미선언"]
    skipped = [r for r in rows if r[1] == "건너뜀"]
    print(f"\n{len(rows) - len(bad) - len(pend) - len(undecl) - len(skipped)}/{len(rows)} 통과, "
          f"어긋남 {len(bad)}개, 대조 불가 {len(pend)}개(근거를 적어 선언한 자리)"
          + (f", 건너뜀 {len(skipped)}개(빠른 모드)" if skipped else ""))
    if bad:
        print("문서와 실제가 어긋났습니다. 실제 값이 맞으면 문서를 고치고, 문서가 맞으면 결과 파일을 확인합니다. (종료 코드 1)")
        return 1
    if undecl:
        print("근거 없이 대조를 건너뛴 자리가 있습니다. 검사를 끝낸 것이 아닙니다. (종료 코드 2)")
        return 2
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_doc_numbers_selftest import main as selftest_main
        sys.exit(selftest_main())
    sys.exit(run())

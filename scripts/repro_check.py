"""재실행 점검(V11).

같은 코드를 처음부터 한 번 더 돌려서 결과가 같은지 확인함.
- 1, 3, 4, 5, 6단계를 results/rerun/ 폴더로 다시 실행함(PFM_OUT 환경변수 사용).
- 두 번째 실행은 조건을 하나 바꿈. PYTHONHASHSEED 를 다른 값으로 두어, 집합·사전 순회
  순서가 결과에 섞여 있으면 드러나게 함.
- 2단계(특징 추출)는 전체를 다시 하면 20분 이상 걸리므로, 학습셋 앞 256장을 두 모델로 다시 추출해
  저장된 특징과의 최대 절대 오차를 비교함.
- 두 실행의 JSON에서 숫자 값을 모두 꺼내 최대 차이를 기록함 → results/repro_check.json
- 기록만 하지 않고 판정함. 어긋난 항목이 있으면 종료 코드 1 로 끝남.

허용 오차
    지표·특징 모두 0 으로 둠. 2026-12-07 측정에서 숫자 314개와 특징 2개 모델이 전부 차이
    0.0 이었기 때문임. 환경이 바뀌어 부동소수 잡음이 생기면 이 검사가 미달을 내고, 그때
    원인(라이브러리 버전)을 확인한 뒤 기준을 정하는 쪽이 맞음. 통과시키려고 미리 느슨하게
    두지 않음. 다만 지표의 max_abs_diff 는 소수 6자리로 둥글려 적으므로 1e-6 아래 차이는
    보이지 않음 - 이 검사의 한계임.

이 검사 자체의 역방향 시험
    python scripts/repro_check.py --selftest 로 판정 함수에 일부러 어긋난 보고서를 넣어
    미달이 뜨는지 봄. 데이터 없이 돌아가므로 CI 에서도 함.
"""
import json
import os
import subprocess
import sys

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

FILES = ["step1_data.json", "step3_linear_probe.json", "step4_label_efficiency.json", "step5_embedding.json", "step6_toy_mil.json"]

# 허용 오차. 위 docstring 에 근거를 적어 두었습니다.
TOL_METRIC = 0.0
TOL_FEATURE = 0.0


def numeric_leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from numeric_leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from numeric_leaves(v, f"{prefix}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, float(obj)


def judge(report):
    """보고서를 보고 어긋난 항목을 돌려줍니다. 빈 목록이면 통과입니다.

    데이터를 읽지 않는 순수 함수로 떼어 두었습니다. 그래야 --selftest 가 데이터 없이
    이 판정을 시험할 수 있습니다.
    """
    bad = []

    if not report.get("subset_sha256_equal"):
        bad.append("두 실행의 부분집합 sha256 이 다름 - 같은 입력으로 돌지 않았습니다")

    metrics = report.get("metrics") or {}
    if not metrics:
        bad.append("비교한 결과 파일이 없음 - 비교가 비어 있는데 통과로 적으면 안 됩니다")
    for f, v in sorted(metrics.items()):
        n = v.get("n_values", 0)
        if n == 0:
            bad.append(f"{f}: 비교한 숫자가 0개 - 파일이 비었거나 키가 전부 어긋났습니다")
        if v.get("missing_keys"):
            bad.append(f"{f}: 한쪽에만 있는 키 {v['missing_keys']}개 - 두 실행의 결과 구조가 다릅니다")
        d = v.get("max_abs_diff", 0.0)
        if d > TOL_METRIC:
            bad.append(f"{f}: 두 실행의 값이 다름 - 최대 차이 {d} ({v.get('worst_key')}), "
                       f"허용 {TOL_METRIC}")

    feat = report.get("feature_reextraction_256") or {}
    if not feat:
        bad.append("특징 재추출 비교가 없음 - 2단계가 재현되는지 확인되지 않았습니다")
    for name, v in sorted(feat.items()):
        d = v.get("max_abs_diff", 0.0)
        if d > TOL_FEATURE:
            scale = v.get("feature_scale(mean_abs)")
            bad.append(f"특징 재추출({name}): 저장된 특징과 다름 - 최대 차이 {d}, "
                       f"특징 크기 평균 {scale}, 허용 {TOL_FEATURE}")
    return bad


def collect():
    """두 번 돌리고 보고서를 만듭니다. 데이터와 저장된 특징이 있어야 합니다."""
    import numpy as np

    from common import FEAT, ROOT, SUBSET_NPZ

    rerun = ROOT / "results" / "rerun"
    # 조건을 하나 바꿉니다 - 출력 폴더와 함께 해시 시드도 다르게 둡니다. 집합 순회 순서가
    # 결과에 섞여 있으면 이 차이로 드러납니다.
    env = dict(os.environ, PFM_OUT=str(rerun), PYTHONHASHSEED="12345")
    for s in ["step1_look_at_data.py", "step3_linear_probe.py", "step4_label_efficiency.py", "step5_embedding_map.py", "step6_toy_mil.py"]:
        print("rerun:", s, flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / s)], check=True, env=env)

    report = {"condition_changed": "PFM_OUT(출력 폴더) 와 PYTHONHASHSEED=12345"}
    a1 = json.loads((ROOT / "results" / "step1_data.json").read_text(encoding="utf-8"))
    a2 = json.loads((rerun / "results" / "step1_data.json").read_text(encoding="utf-8"))
    report["subset_sha256_equal"] = a1["subset_sha256"] == a2["subset_sha256"]

    per_file = {}
    for f in FILES:
        r1 = dict(numeric_leaves(json.loads((ROOT / "results" / f).read_text(encoding="utf-8"))))
        r2 = dict(numeric_leaves(json.loads((rerun / "results" / f).read_text(encoding="utf-8"))))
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
    return report


def selftest():
    """판정 함수에 일부러 어긋난 보고서를 넣어 미달이 뜨는지 봅니다.

    왜 필요한지
        2026-12-07 까지 이 검사는 차이를 계산해 적기만 하고 판정을 하지 않았습니다. 재실행이
        어긋나도 종료 코드 0 으로 끝났고, 숫자를 사람이 읽어야 알 수 있었습니다. 판정을 넣은
        김에 그 판정이 실제로 잡는지도 시험으로 남깁니다.

    데이터가 없어도 돌아갑니다 - 보고서를 손으로 만들어 judge() 에만 넣습니다. 그래서 CI 에서
    돌릴 수 있습니다. 실제 데이터로 돌린 결과는 results/repro_check.json 에 남습니다.
    """
    def clean():
        return {
            "subset_sha256_equal": True,
            "metrics": {f: {"n_values": 20, "missing_keys": 0, "max_abs_diff": 0.0,
                            "worst_key": "/x"} for f in FILES},
            "feature_reextraction_256": {
                "resnet50_imagenet": {"max_abs_diff": 0.0, "feature_scale(mean_abs)": 0.06},
                "phikon": {"max_abs_diff": 0.0, "feature_scale(mean_abs)": 1.26},
            },
        }

    def m_sha(r):
        r["subset_sha256_equal"] = False
        return "부분집합 sha256 이 두 실행에서 다르게"

    def m_diff(r):
        r["metrics"]["step3_linear_probe.json"]["max_abs_diff"] = 1e-06
        return "지표 한 개의 최대 차이를 1e-06 으로"

    def m_missing(r):
        r["metrics"]["step4_label_efficiency.json"]["missing_keys"] = 2
        return "한쪽에만 있는 키 2개로"

    def m_empty(r):
        r["metrics"]["step5_embedding.json"]["n_values"] = 0
        return "비교한 숫자를 0개로"

    def m_nometrics(r):
        r["metrics"] = {}
        return "비교한 결과 파일 목록을 비움"

    def m_nofeat(r):
        r["feature_reextraction_256"] = {}
        return "특징 재추출 비교를 비움"

    def m_feat(r):
        r["feature_reextraction_256"]["phikon"]["max_abs_diff"] = 0.001
        return "특징 재추출 최대 차이를 0.001 로"

    cases = [
        ("Q01 입력이 달라짐", m_sha, "부분집합 sha256 이 다름"),
        ("Q02 지표 값이 달라짐", m_diff, "두 실행의 값이 다름"),
        ("Q03 결과 구조가 달라짐", m_missing, "한쪽에만 있는 키"),
        ("Q04 비교한 숫자가 0개", m_empty, "비교한 숫자가 0개"),
        ("Q05 비교 자체가 비어 있음", m_nometrics, "비교한 결과 파일이 없음"),
        ("Q06 특징 재추출 비교가 빠짐", m_nofeat, "특징 재추출 비교가 없음"),
        ("Q07 특징이 재현되지 않음", m_feat, "저장된 특징과 다름"),
    ]

    print("=== 재실행 점검 판정의 역방향 시험 ===")
    print(f"허용 오차: 지표 {TOL_METRIC}, 특징 {TOL_FEATURE}")
    print("")

    base = judge(clean())
    control_ok = not base
    mark = "통과" if control_ok else "미달"
    print(f"  [대조] 어긋난 데 없는 보고서 - {mark}" + (f" {base}" if base else " (미달 0건)"))

    results = []
    for name, mutate, expect in cases:
        r = clean()
        what = mutate(r)
        found = judge(r)
        said = any(expect in line for line in found)
        ok = bool(found) and said
        why = f"미달 {len(found)}건 · {what}"
        if not said:
            why += f', 기대 문구 "{expect}" 가 없음'
        results.append((name, ok, why))
        print(f"  [{'잡아냄' if ok else '놓침'}] {name} - {why}")

    n = sum(1 for _, ok, _ in results if ok)
    print("")
    print(f"대조 {'통과' if control_ok else '미달'} · 변조 {n} / {len(results)} 통과")
    return 0 if (control_ok and n == len(results)) else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()

    report = collect()
    print(json.dumps(report, ensure_ascii=False, indent=1))
    bad = judge(report)
    print("")
    if bad:
        print("=== 어긋난 항목 ===")
        for line in bad:
            print("  " + line)
        print("")
        print(f"재실행 점검 미달 - {len(bad)}건")
        return 1
    print(f"재실행 점검 통과 - 숫자 {sum(v['n_values'] for v in report['metrics'].values())}개와 "
          f"특징 2개 모델이 허용 오차 안, 입력 sha256 일치")
    return 0


if __name__ == "__main__":
    sys.exit(main())

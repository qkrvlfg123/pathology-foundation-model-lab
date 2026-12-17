"""전체 실행: 데이터 확인 → 0~6단계 → 재실행 점검 → 검증 리포트.

사용법:  PYTHONIOENCODING=utf-8 .venv/Scripts/python scripts/run_all.py [--skip-repro]
- 데이터 파일이 없으면 Zenodo에서 받고 md5를 확인함.
- 특징(features/*.npy)이 이미 있으면 2단계는 건너뜀(재계산하려면 features/ 폴더를 지우면 됨).
"""
import hashlib
import subprocess
import sys
import time
import urllib.request

from common import RAW_NPZ, ROOT, ZENODO_MD5

# Windows 기본 코드페이지(cp949)에서 ― 같은 문자가 깨지지 않게 합니다.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

URL = "https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1"
STEPS = [
    "step0_data_audit.py",
    "step1_look_at_data.py",
    "step2_extract_features.py",
    "step3_linear_probe.py",
    "step4_label_efficiency.py",
    "step5_embedding_map.py",
    "step6_toy_mil.py",
]


def md5sum(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def run(script, env=None):
    t0 = time.time()
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True, env=env)
    print(f"=== {script} 완료 {time.time() - t0:.0f}s ===", flush=True)


def main():
    if not RAW_NPZ.exists():
        print("데이터 다운로드:", URL)
        urllib.request.urlretrieve(URL, RAW_NPZ)
    got = md5sum(RAW_NPZ)
    assert got == ZENODO_MD5, f"md5 불일치: {got} != {ZENODO_MD5} (파일이 깨졌거나 다른 버전임)"
    print("md5 확인 완료:", got)
    for s in STEPS:
        run(s)
    if "--skip-repro" not in sys.argv:
        run("repro_check.py")
    run("validate.py")


if __name__ == "__main__":
    main()

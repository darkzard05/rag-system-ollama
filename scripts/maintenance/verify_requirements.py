"""
requirements/base.txt와 windows.txt 사이의 버전 일관성을 검사합니다.
보안 패치가 반영되었는지 확인하고, 플랫폼 공통 패키지들의 버전이 일치하는지 체크합니다.
아울러 CI가 실제로 설치하는 파일들(ci-tools, requirements.txt, Windows에서는
requirements-win.txt)이 pip으로 해석 가능한지도 dry-run으로 확인합니다.
깨진 요구사항(없는 패키지 등)은 정적 검사로는 잡히지 않지만 CI 설치 단계에서는
실패하기 때문입니다.
"""

import os
import re
import subprocess
import sys
from pathlib import Path


def parse_requirements(file_path):
    reqs = {}
    if not file_path.exists():
        return reqs

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # 주석 및 빈 줄 제외
            if not line or line.startswith("#") or line.startswith("-r"):
                continue

            # 패키지명과 버전 추출 (예: package==1.2.3, package>=1.2.3)
            match = re.match(r"^([a-zA-Z0-9\-_\[\]]+)([=<>!~]+.*)$", line)
            if match:
                name = match.group(1).lower().replace("_", "-")
                version = match.group(2)
                reqs[name] = version
            else:
                # 버전 없이 패키지만 명시된 경우
                name = line.lower().replace("_", "-")
                reqs[name] = "any"
    return reqs


def check_resolvable(root):
    """pip dry-run every requirements file CI installs.

    Mirrors ci.yml install inputs: ci-tools.txt (all jobs), requirements.txt
    (test job), requirements-win.txt (test job, Windows only -- a
    non-Windows host cannot prove Windows resolvability, so it is skipped
    there rather than false-red).
    """
    files = [root / "requirements" / "ci-tools.txt", root / "requirements.txt"]
    win_file = root / "requirements-win.txt"
    if os.name == "nt" and win_file.exists():
        files.append(win_file)

    errors = []
    for req_file in files:
        rel = req_file.relative_to(root)
        if not req_file.exists():
            errors.append(f"[Missing] required requirements file: {rel}")
            continue
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--dry-run",
                    "--disable-pip-version-check",
                    "-r",
                    str(req_file),
                ],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"[Resolve] dry-run for {rel} could not run: {exc}")
            continue
        if result.returncode != 0:
            tail = "\n".join((result.stdout + result.stderr).splitlines()[-5:])
            errors.append(f"[Resolve] pip cannot resolve {rel}:\n{tail}")
    return errors


def main():
    root = Path(__file__).parent.parent.parent
    base_file = root / "requirements" / "base.txt"
    win_file = root / "requirements" / "windows.txt"

    base_reqs = parse_requirements(base_file)
    win_reqs = parse_requirements(win_file)

    errors = []

    # 1. 공통 패키지 버전 일관성 체크
    common_packages = set(base_reqs.keys()) & set(win_reqs.keys())
    # 플랫폼 종속적인 것은 제외 (예: torch는 인덱스 url이 다름)
    platform_specific = {"torch"}

    for pkg in common_packages:
        if pkg in platform_specific:
            continue

        if base_reqs[pkg] != win_reqs[pkg]:
            errors.append(
                f"[Mismatch] {pkg}: base({base_reqs[pkg]}) != windows({win_reqs[pkg]})"
            )

    # 2. 필수 보안 패치 버전 체크
    security_checks = {
        "starlette": ">=0.49.1",
        "fastapi": "==0.133.1",
        "pillow": ">=13.0.0",
        "streamlit": "==1.66.1",
    }

    for pkg, min_version in security_checks.items():
        if (
            pkg in base_reqs
            and base_reqs[pkg] != min_version
            and not base_reqs[pkg].startswith(min_version)
        ):
            # 간단하게 문자열 비교로 처리
            if pkg == "starlette" and ">=" in base_reqs[pkg]:
                continue
            errors.append(
                f"[Security] {pkg} version should be {min_version} in base.txt"
            )

        if (
            pkg in win_reqs
            and win_reqs[pkg] != min_version
            and not win_reqs[pkg].startswith(min_version)
        ):
            errors.append(
                f"[Security] {pkg} version should be {min_version} in windows.txt"
            )

    # 3. ci-tools vs windows pinned versions must agree: CI's test job
    # installs ci-tools first and requirements-win.txt second, so the
    # windows pin silently wins any disagreement (and a downgrade there
    # can fail the install). Per-file dry-runs cannot see cross-file pins.
    ci_tools_reqs = parse_requirements(root / "requirements" / "ci-tools.txt")
    for pkg in sorted(set(ci_tools_reqs) & set(win_reqs)):
        ci_pin, win_pin = ci_tools_reqs[pkg], win_reqs[pkg]
        if ci_pin.startswith("==") and win_pin.startswith("==") and ci_pin != win_pin:
            errors.append(f"[Mismatch] {pkg}: ci-tools({ci_pin}) != windows({win_pin})")

    errors.extend(check_resolvable(root))

    if errors:
        for err in errors:
            print(err)
        print("\nError: Requirements files are inconsistent or have security risks.")
        sys.exit(1)

    print("Success: Requirements files are consistent and secure.")
    sys.exit(0)


if __name__ == "__main__":
    main()

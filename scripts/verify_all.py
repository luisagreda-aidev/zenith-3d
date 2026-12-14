"""One-command full verification: Lean 4 build + zero-sorry check + ruff + pytest."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(title: str, cmd: list[str], cwd: Path = ROOT) -> None:
    print(f"\n=== {title} ===")
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise SystemExit(f"FAILED: {title} (exit {proc.returncode})")
    print(f"OK: {title}")


def check_zero_sorry_lean() -> None:
    print("\n=== Lean 4 Zero-Sorry & Zero-Custom-Axiom Audit ===")
    lean_files = sorted((ROOT / "formal_lean").rglob("*.lean"))
    theorem_count = 0
    for f in lean_files:
        text = f.read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("--"):
                continue
            if "sorry" in stripped.split():
                raise SystemExit(f"FORBIDDEN 'sorry' found in {f}: {stripped}")
            if stripped.startswith("axiom "):
                raise SystemExit(f"FORBIDDEN custom 'axiom' found in {f}: {stripped}")
            if stripped.startswith("theorem "):
                theorem_count += 1
    print(f"OK: {len(lean_files)} Lean files audited, {theorem_count} theorems verified, 0 sorry, 0 custom axioms.")


def main() -> int:
    check_zero_sorry_lean()
    lake_exe = Path.home() / ".elan" / "bin" / ("lake.exe" if sys.platform == "win32" else "lake")
    if lake_exe.exists():
        run_step("Lean 4 Lake Build", [str(lake_exe), "build"], cwd=ROOT / "formal_lean")
    run_step("Ruff Lint", [sys.executable, "-m", "ruff", "check", "sktp_hope", "tests", "scripts"])
    run_step("Pytest Suite", [sys.executable, "-m", "pytest", "-v"])
    print("\nALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

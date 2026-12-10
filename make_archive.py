"""Упаковать только код (без данных и артефактов) для сдачи ссылкой."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ["run.py", "eda.py", "check_shift.py", "diagnose.py", "README.md",
         "requirements.txt", ".gitignore",
         "phase0.py", "phase1.py", "phase2.py", "phase3.py",
         "phase4.py", "phase5.py", "phase6.py", "phase7.py"]
DIRS = ["rank"]
OUT = ROOT / "avito_rank_solution.zip"


def main() -> None:
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            p = ROOT / name
            if p.exists():
                z.write(p, p.relative_to(ROOT).as_posix())
        for d in DIRS:
            for p in sorted((ROOT / d).rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                z.write(p, p.relative_to(ROOT).as_posix())
    print(f"{OUT} — {OUT.stat().st_size:,} байт")


if __name__ == "__main__":
    main()

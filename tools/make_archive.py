"""Упаковать только код (без данных и артефактов) для сдачи ссылкой."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["run.py", "README.md", "requirements.txt", ".gitignore"]
DIRS = ["rank", "experiments", "tools", "colab"]
OUT = ROOT / "artifacts" / "avito_rank_solution.zip"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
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

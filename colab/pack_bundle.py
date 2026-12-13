"""Упаковать colab_bundle в zip для загрузки в Google Drive.

  python colab/pack_bundle.py --src colab_bundle --out avito_colab_bundle.zip
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="colab_bundle")
    ap.add_argument("--out", default="avito_colab_bundle.zip")
    a = ap.parse_args()
    src = Path(a.src)
    out = Path(a.out)
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(src).as_posix())
    print(f"{out}: {out.stat().st_size / 1e6:.1f} МБ")


if __name__ == "__main__":
    main()

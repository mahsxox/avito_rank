"""
Точка входа.

  python run.py eda      --data data
  python run.py features --data data --art artifacts
  python run.py val      --data data --art artifacts --val-day 4
  python run.py submit   --data data --art artifacts --out submission.csv
  python run.py all      --data data --art artifacts
"""
import argparse
import json

from rank import pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["eda", "features", "val", "submit", "all"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--val-day", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2500)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--force", action="store_true", help="пересчитать признаки")
    ap.add_argument("--reuse", action="store_true", help="не переобучать финальные модели")
    ap.add_argument("--no-pack", action="store_true")
    ap.add_argument("--no-tune-weights", action="store_true")
    a = ap.parse_args()

    if a.mode == "eda":
        import eda
        eda.main(a.data)
    elif a.mode == "features":
        pipeline.prepare_features(a.data, a.art, force=a.force)
    elif a.mode == "val":
        pipeline.run_validation(a.data, a.art, a.val_day, a.rounds,
                                tune_weights=not a.no_tune_weights)
    elif a.mode == "submit":
        pipeline.run_submit(a.data, a.art, a.out, pack=not a.no_pack, reuse=a.reuse)
    else:
        pipeline.prepare_features(a.data, a.art, force=a.force)
        pipeline.run_validation(a.data, a.art, a.val_day, a.rounds,
                                tune_weights=not a.no_tune_weights)
        pipeline.run_submit(a.data, a.art, a.out, pack=not a.no_pack, reuse=a.reuse)


if __name__ == "__main__":
    main()

"""Build the three LightGBM upload pickles for data v6.0.

Run from the repo root with the venv that matches Numerai's Python 3.12 compute image:
  .venv_numerai312/bin/python numerai/v6_models/build_lgbm_models.py

Writes to numerai/v6_models/out/:
  example_v6.pkl   small features, target (== target_jupiter_60)
  fn_v6.pkl        medium features, predictions 50% neutralized to the features per date
  te_v6.pkl        medium features, rank average of three targets

All models train on every 4th date of train + validation, newest date always kept.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cloudpickle
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "v6.0"
OUT = Path(__file__).parent / "out"

p = argparse.ArgumentParser()
p.add_argument("--date-stride", type=int, default=4)
p.add_argument("--trees", type=int, default=2000)
p.add_argument("--only", nargs="*", default=["example", "fn", "te"])
args = p.parse_args()

assert sys.version_info[:2] == (3, 12), f"build with Python 3.12, not {sys.version}"

feature_sets = json.load(open(DATA / "features.json"))["feature_sets"]
small = [f for f in feature_sets["small"] if f != "feature_country"]
medium = [f for f in feature_sets["medium"] if f != "feature_country"]
TE_TARGETS = ["target", "target_jupiter_20", "target_factor_neutral_20"]
FN_PROPORTION = 0.5


def load(columns):
    frames = []
    for name, filters in [("train.parquet", None), ("validation.parquet", [("data_type", "==", "validation")])]:
        frames.append(pd.read_parquet(DATA / name, columns=["date"] + columns, filters=filters))
    df = pd.concat(frames, ignore_index=True)
    dates = sorted(df["date"].unique())
    keep = set(dates[::-1][::args.date_stride])
    df = df[df["date"].isin(keep)]
    return df


def fit(df, features, target):
    rows = df.dropna(subset=[target])
    model = lgb.LGBMRegressor(
        n_estimators=args.trees,
        learning_rate=0.01,
        max_depth=5,
        num_leaves=2**5 - 1,
        colsample_bytree=0.1,
        verbosity=-1,
    )
    t0 = time.time()
    model.fit(rows[features], rows[target])
    print(f"  fit {target} on {len(rows):,} rows, {rows['date'].nunique()} dates, "
          f"{len(features)} features in {time.time() - t0:.0f}s", flush=True)
    return model


def save(predict, name):
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    with open(path, "wb") as f:
        cloudpickle.dump(predict, f)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def make_example(model, features):
    def predict(live_features, live_benchmark_models=None):
        import pandas as pd

        live_predictions = model.predict(live_features[features])
        submission = pd.Series(live_predictions, index=live_features.index).rank(pct=True)
        return submission.to_frame("prediction")

    return predict


def make_fn(model, features, proportion):
    def predict(live_features, live_benchmark_models=None):
        import numpy as np
        import pandas as pd

        raw = pd.Series(model.predict(live_features[features]), index=live_features.index)
        groups = live_features["date"] if "date" in live_features.columns else pd.Series(0, index=live_features.index)
        out = []
        for _, idx in raw.groupby(groups).groups.items():
            score = raw.loc[idx].rank(pct=True).to_numpy() - 0.5
            x = live_features.loc[idx, features].to_numpy(dtype=np.float64)
            x = np.hstack([x - x.mean(axis=0), np.ones((len(x), 1))])
            exposure = x @ np.linalg.lstsq(x, score, rcond=None)[0]
            neutral = score - proportion * exposure
            out.append(pd.Series(neutral, index=idx).rank(pct=True))
        return pd.concat(out).reindex(live_features.index).to_frame("prediction")

    return predict


def make_te(models, features):
    def predict(live_features, live_benchmark_models=None):
        import pandas as pd

        ranks = [pd.Series(m.predict(live_features[features]), index=live_features.index).rank(pct=True)
                 for m in models]
        return (sum(ranks) / len(ranks)).rank(pct=True).to_frame("prediction")

    return predict


if "example" in args.only:
    print("example: small features", flush=True)
    df = load(small + ["target"])
    save(make_example(fit(df, small, "target"), small), "example_v6.pkl")
    del df

if "fn" in args.only or "te" in args.only:
    print("medium features", flush=True)
    df = load(medium + TE_TARGETS)
    base = fit(df, medium, "target")
    if "fn" in args.only:
        save(make_fn(base, medium, FN_PROPORTION), "fn_v6.pkl")
    if "te" in args.only:
        models = [base] + [fit(df, medium, t) for t in TE_TARGETS[1:]]
        save(make_te(models, medium), "te_v6.pkl")

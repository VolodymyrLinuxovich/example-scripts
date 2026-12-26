"""Load upload pickles and run them on v6.0 live data the way Numerai compute does.

  .venv_numerai312/bin/python numerai/v6_models/test_pkls.py numerai/v6_models/out/*.pkl numerai/nn_ender20.pkl
"""
import sys
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "v6.0"

# numerai-predict passes both frames unindexed (RangeIndex) with numerai_ticker and date columns,
# and requires the prediction index to keep every input row exactly once.
live = pd.read_parquet(DATA / "live.parquet")
bench = pd.read_parquet(DATA / "live_benchmark_models.parquet")
assert bench.index.equals(live.index) and bench["numerai_ticker"].equals(live["numerai_ticker"])
tickers = live["numerai_ticker"]
example = pd.read_parquet(DATA / "live_example_preds.parquet").set_index("numerai_ticker")["signal"]

ok = True
for path in sys.argv[1:]:
    with open(path, "rb") as f:
        predict = cloudpickle.load(f)
    pred = predict(live.copy(), bench.copy())
    checks = {
        "is DataFrame with prediction": isinstance(pred, pd.DataFrame) and list(pred.columns) == ["prediction"],
        "index matches live": pred.index.equals(live.index),
        "no NaN": bool(pred["prediction"].notna().all()),
        "in [0, 1]": bool(pred["prediction"].between(0, 1).all()),
    }
    p = pred["prediction"]
    corr_ex = p.corr(example.reindex(tickers.loc[p.index]).set_axis(p.index), method="spearman")
    corr_bench = p.corr(bench["lgbm_jupiter_60"].loc[p.index], method="spearman")
    passed = all(checks.values())
    ok &= passed
    print(f"{Path(path).name}: {'PASS' if passed else 'FAIL'} {checks} "
          f"rows={len(p)} unique={p.nunique()} corr_example={corr_ex:.3f} corr_lgbm_jupiter_60={corr_bench:.3f}")
sys.exit(0 if ok else 1)

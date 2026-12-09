"""Per-item AutoARIMA for every CV window (and the final origin), run in parallel.

This is the slowest computation in the project (823 items x 4 windows), so it
runs as a script that can use all CPU cores and caches its results in
results/cache/. Notebook 04 reads the cache.

    python src/run_item_arima.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import afcs  # noqa: E402


def main():
    warnings.filterwarnings("ignore")
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, HistoricAverage
    D = afcs.load_data()
    Y, items, dates = D["Y"], D["items"], D["cal"].date.values
    cache = afcs.RES / "cache"
    cache.mkdir(exist_ok=True)
    for o in afcs.ORIGINS:
        out = cache / f"item_arima_{o}.npy"
        if out.exists():
            continue
        sf = StatsForecast(models=[AutoARIMA(season_length=7, max_p=2, max_q=2, max_P=1, max_Q=1, alias="ARIMA")],
                           freq="D", n_jobs=-1, fallback_model=HistoricAverage())
        sf.fit(afcs.long_frame(Y, items, dates, o - 730, o))
        np.save(out, afcs.wide_from_sf(sf.predict(h=afcs.H), items, "ARIMA"))
        if o == afcs.ORIGINS[-1]:
            orders = np.array([sf.fitted_[i, 0].model_["arma"] if hasattr(sf.fitted_[i, 0], "model_") else [-1] * 7
                               for i in range(len(items))])
            np.save(cache / "item_arima_orders_1913.npy", orders)
        print("done", o, flush=True)


if __name__ == "__main__":
    main()

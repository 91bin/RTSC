"""Module-level constants: dataset paths, model name, placeholder cutoff."""
from __future__ import annotations

from pathlib import Path

_MC_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _MC_PARENTS[3] if len(_MC_PARENTS) > 3 else _MC_PARENTS[-1]
MODEL_NAME = "RTSC-Former"
PLACEHOLDER_CUTOFF = -123320.0
DTML_DATASET_PATHS = {
    "ACL18": ("ACL18/price/ourpped", "ACL18/price/trading_dates.csv"),
    "KDD17": ("KDD17/ourpped", "KDD17/trading_dates.csv"),
    "NDX100": ("NDX100/ourpped", "NDX100/trading_dates.csv"),
    "CSI300": ("CSI300/ourpped", "CSI300/trading_dates.csv"),
    "NI225": ("NI225/ourpped", "NI225/trading_dates.csv"),
    "FTSE100": ("FTSE100/ourpped", "FTSE100/trading_dates.csv"),
}

DTML_FIXED_SPLITS = {
    "ACL18": ("2014-01-02", "2015-08-03", "2015-10-01"),
    "KDD17": ("2007-01-03", "2015-01-02", "2016-01-04"),
}

# Per-dataset stock names to drop from the DTML panel. These stocks have long
# leading placeholder (-123321) runs (pre-IPO / listing-date gaps) that make
# them effectively unusable for the panel's training window.
#   ACL18:  AGFS (401/652 leading bad), BABA (357/652)
#   NDX100: CDW (151), GOOG (344), KHC (659), PYPL (669), TEAM (771) — all out of 1259
DTML_STOCK_EXCLUDE = {
    "ACL18": {"AGFS", "BABA"},
    "NDX100": {"CDW", "GOOG", "KHC", "PYPL", "TEAM"},
}

# Datasets where every stock (and, for KDD17, also the market-index CSV) shares
# the same leading -123321 placeholder prefix from preprocessing. We slice these
# rows off both the panel arrays and the trading_dates list so the effective
# dataset starts at the first real trading day.
DTML_LEADING_TRIM = {
    "KDD17": 29,
    "CSI300": 28,
}

CUSTOM_PKL_DATASETS = {
    "NASDAQ_TOP_175": {
        # NASDAQ-listed (exchg=14) + PIT top-175 by market cap.
        # Compustat pkl with on-the-fly 11-feature ACL18-style price / MA disparity
        # engineering. Uses NASDAQ Composite (^IXIC) as market-index feature.
        "pkl_path": "custom_usa/price_US.pkl",
        "feature_compute": "compustat_acl18",
        "label_col": "close_return",
        "close_col": "close",
    },
}


ACL18_STYLE_FEATURE_COLS = [
    "acl_open_close_pct",
    "acl_high_close_pct",
    "acl_low_close_pct",
    "acl_close_return_pct",
    "acl_adj_close_return_pct",
    "acl_ma5_disparity_pct",
    "acl_ma10_disparity_pct",
    "acl_ma15_disparity_pct",
    "acl_ma20_disparity_pct",
    "acl_ma25_disparity_pct",
    "acl_ma30_disparity_pct",
]



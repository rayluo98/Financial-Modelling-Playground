"""Validate user-supplied snapshots without reading any default data."""
import numpy as np
import pandas as pd

KEYS = ["event", "index", "sid"]
VALUES = ["old", "new", "price", "aum", "adv20"]
TIMES = ["announced", "asof", "close"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_events(path):
    """Optional CSV adapter. Caller must explicitly supply the source."""
    return validate_events(pd.read_csv(path, dtype=str, keep_default_na=False))


def validate_events(frame):
    """Return a validated copy of an in-memory event table."""
    x = frame.copy()
    check(not x.empty, "Empty input")
    required = KEYS + VALUES + TIMES + ["mode"]
    if "mode" in x and x["mode"].eq("float").any():
        required += ["old_iwf", "new_iwf"]
    missing = sorted(set(required) - set(x.columns))
    check(not missing, f"Missing columns: {missing}")
    for k in KEYS + ["mode"]:
        check(x[k].notna().all(), "Missing " + k)
        x[k] = x[k].astype(str).str.strip()
        check(x[k].ne("").all(), "Blank " + k)
    for k in TIMES:
        check(x[k].astype(str).str.contains(r"(?:Z|[+-]\d\d:\d\d)$").all(),
              "Time zone required for " + k)
        x[k] = pd.to_datetime(x[k], utc=True, format="ISO8601")
    for k in VALUES:
        x[k] = pd.to_numeric(x[k], errors="raise")
        check(x[k].notna().all() and np.isfinite(x[k]).all(), "Invalid " + k)
    check(not x.duplicated(KEYS).any(), "Duplicate event/index/security")
    check((x.announced.le(x["asof"]) & x["asof"].lt(x.close)).all(), "Invalid event timing")
    check(x.groupby("event")[["asof", "close"]].nunique().eq(1).all().all(),
          "Use one forecast and implementation per event")
    check((x[["price", "aum", "adv20"]] > 0).all().all(), "Nonpositive market data")
    check((x[["old", "new"]] >= 0).all().all(), "Negative basket input")
    check(x.groupby(["event", "sid"])[["price", "adv20"]].nunique().eq(1).all().all(),
          "Inconsistent prices or ADV")
    check(x["mode"].isin(["weight", "shares", "float"]).all(), "Unknown mode")
    check(x.groupby(["event", "index"])[["mode", "aum"]].nunique().eq(1).all().all(),
          "Mixed mode or AUM")
    mask = x["mode"].eq("float")
    if mask.any():
        for col in ("old_iwf", "new_iwf"):
            x[col] = pd.to_numeric(x[col].where(mask, 1))
            check(x[col].notna().all() and x[col].between(0, 1, inclusive="right").all(), "IWF outside (0,1]")
    return x

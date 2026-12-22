"""Mechanical target changes. Inputs are USD and decimal weights, one snapshot."""
from math import fsum, isclose, isfinite


def _positive(value):
    if not isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive number")
    return value


def weights(index_shares, prices):
    """One complete basket, keyed by security ID. Omit confirmed nonmembers."""
    values = {s: _positive(q) * _positive(prices[s]) for s, q in index_shares.items()}
    total = _positive(fsum(values.values()))
    return {s: v / total for s, v in values.items()}


def basket(frame, side):
    """Explicit zero means absent. Shares are already float-adjusted."""
    mode = frame["mode"].iloc[0]
    values = frame[side]
    if mode == "weight":
        return values.to_dict()
    if mode == "float":
        values = values * frame[side + "_iwf"]
    return weights(values[values > 0].to_dict(), frame.price.to_dict())

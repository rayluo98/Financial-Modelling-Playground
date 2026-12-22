"""Mechanical target changes. Inputs are USD and decimal weights, one snapshot."""
from math import fsum, isclose
from .index_weights import weights, _positive, basket


def estimate(baskets, prices):
    """Map each index to (tracking USD, old weights, new weights).
    Return signed dollar demand by index and (net USD, net shares) by security.
    Use full baskets, a common price snapshot and non-overlapping AUM.
    """
    if not baskets:
        raise ValueError("No indexes supplied")
    legs = {}
    for idx, (aum, old, new) in baskets.items():
        _positive(aum)
        for w in (old, new):
            if any(v < 0 for v in w.values()) or not isclose(
                fsum(w.values()), 1.0, abs_tol=1e-6
            ):
                raise ValueError(f"{idx}: expected full decimal weights summing to 1")
        legs[idx] = {s: aum * (new.get(s, 0) - old.get(s, 0))
                     for s in sorted(old.keys() | new.keys())}
    result = {}
    for s in sorted(set().union(*legs.values())):
        usd = fsum(row.get(s, 0) for row in legs.values())
        result[s] = (usd, usd / _positive(prices[s]))
    return legs, result


def calculate(events):
    """Compute index legs and net demand from an explicitly supplied DataFrame."""
    import pandas as pd
    from .data_loader import validate_events
    events = validate_events(events)
    detail, summary = [], []
    for event, group in events.groupby("event"):
        stocks = group.drop_duplicates("sid").set_index("sid")
        baskets = {}
        for index, frame in group.groupby("index"):
            frame = frame.set_index("sid")
            baskets[index] = (frame.aum.iloc[0], basket(frame, "old"), basket(frame, "new"))
        legs, net = estimate(baskets, stocks.price.to_dict())
        for index, amounts in legs.items():
            aum, old, new = baskets[index]
            for sid, usd in amounts.items():
                detail.append(dict(event=event, index=index, sid=sid, aum=aum,
                                   w_old=old.get(sid, 0), w_new=new.get(sid, 0),
                                   delta_weight=new.get(sid, 0) - old.get(sid, 0), flow_usd=usd, flow_shares=usd / stocks.at[sid, "price"]))
        for sid, (usd, qty) in net.items():
            s = stocks.loc[sid]
            flows = [v.get(sid, 0) for v in legs.values()]
            summary.append(dict(event=event, sid=sid, announced=group.announced.max(),
                                asof=s["asof"], close=s.close, price=s.price, adv20=s.adv20,
                                buys_usd=fsum(max(v, 0) for v in flows),
                                sells_usd=fsum(max(-v, 0) for v in flows),
                                net_usd=usd, net_shares=qty, flow_adv=qty / s.adv20))
    return pd.DataFrame(detail), pd.DataFrame(summary)

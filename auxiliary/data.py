"""Load the public bid data and build the bid-gap samples used by the screen.

Each loader returns a DataFrame with one row per bid and two columns:
``difference_bid`` (the bid gap Delta) and ``winning`` (1 for the sample that
includes the lowest bidder, 0 for the counterfactual sample with the lowest
bidder removed). This mirrors the cleaning do-files in the authors' package.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def as_stata_float(x):
    """Round values to single precision, as Stata stores ``float`` variables.

    The authors' do-files create the bid gap with ``gen``, whose default type is
    float. Bins have hard edges, so this rounding moves some observations across
    bin boundaries. Pass ``stata_float=False`` to the loaders to use full
    double precision instead.
    """
    return pd.Series(x).astype(np.float32).astype(float).to_numpy()


def bid_gaps(df, auction, bid):
    """Compute Delta for every bid in every auction.

    For non-lowest bidders, Delta is the bid minus the lowest bid. For the
    lowest bidder, it is the bid minus the second-lowest bid (so it is <= 0).
    Ties are kept in file order, as in Stata's ``sort, stable``.
    """
    d = df.sort_values([auction, bid], kind="stable").copy()
    d["rank"] = d.groupby(auction).cumcount() + 1
    lowest = d.groupby(auction)[bid].transform("min")
    lowest_other = d[bid].where(d["rank"] > 1).groupby(d[auction]).transform("min")
    d["difference_bid"] = np.where(
        d["rank"] > 1, d[bid] - lowest, d[bid] - lowest_other
    )
    return d


def _drop_lowest(df, auction, bid):
    """Remove the lowest bid in each auction (first in file order on ties)."""
    d = df.sort_values([auction, bid], kind="stable")
    return d[d.groupby(auction).cumcount() > 0]


def _stack(with_winner, without_winner, stata_float):
    with_winner = with_winner.assign(winning=1)
    without_winner = without_winner.assign(winning=0)
    out = pd.concat([with_winner, without_winner], ignore_index=True)
    out = out.dropna(subset=["difference_bid"])
    if stata_float:
        out["difference_bid"] = as_stata_float(out["difference_bid"])
    return out


def load_ohio(stata_float=True):
    """Ohio school milk auctions (Porter and Zona 1999 data), bids in cents."""
    raw = pd.read_csv(DATA / "ohio_milk_data.csv", index_col=0)
    if stata_float:
        # Stata imports the CSV as float, then stores bid * 100 as float again.
        raw["bid"] = as_stata_float(as_stata_float(raw["bid"]) * 100)
    else:
        raw["bid"] = raw["bid"].astype(float) * 100
    n = raw["number_of_bidders_on_contract"]
    with_winner = bid_gaps(raw[n > 1], "contract_id", "bid")
    # Counterfactual: drop the actual winner, keep auctions with 2+ remaining.
    rest = raw[(n - 1 > 1) & (raw["winning_bid"] == 0)]
    without_winner = bid_gaps(rest, "contract_id", "bid")
    out = _stack(with_winner, without_winner, stata_float)
    return out.rename(columns={"contract_id": "auction"})


def load_japan_muni(stata_float=True):
    """Japanese municipal auctions from Chassang et al. (2022).

    Bids are normalized by the reserve price; Delta and Delta-2 come
    precomputed in the original data.
    """
    raw = pd.read_csv(DATA / "japan_muni_bids.csv")
    if stata_float:
        for c in ["norm_bid", "delta", "delta2"]:
            raw[c] = as_stata_float(raw[c])
    rank = raw.groupby("pid")["norm_bid"].rank(method="first")
    raw.loc[rank == 1, "delta2"] = np.nan
    with_winner = raw[["pid", "delta"]].rename(columns={"delta": "difference_bid"})
    without_winner = raw[["pid", "delta2"]].rename(columns={"delta2": "difference_bid"})
    out = _stack(with_winner, without_winner, stata_float)
    return out.rename(columns={"pid": "auction"})


def load_japan_national(stata_float=True):
    """Japanese national auctions from Chassang et al. (2022).

    ``percent_reserve`` is the bid as a share of the reserve price and
    ``percent_reserveK`` is the K-th lowest bid in the same auction.
    """
    raw = pd.read_parquet(DATA / "japan_national_bids.parquet")
    rank = raw["rank1_p"].fillna(np.inf)  # Stata treats missing as +infinity

    def gap(other):
        return raw["percent_reserve"].astype(float) - raw[other].astype(float)

    delta1 = np.where(rank != 1, gap("percent_reserve1"), gap("percent_reserve2"))
    delta2 = np.where(
        rank > 2,
        gap("percent_reserve2"),
        np.where(rank == 2, gap("percent_reserve3"), np.nan),
    )
    with_winner = pd.DataFrame({"auction": raw["id"], "difference_bid": delta1})
    without_winner = pd.DataFrame({"auction": raw["id"], "difference_bid": delta2})
    return _stack(with_winner, without_winner, stata_float)


def load_georgia(stata_float=True):
    """Georgian national procurement auctions (Wachs and Kertesz 2019).

    Bids are ``relative_cost``, the bid divided by the estimated contract value.
    """
    raw = pd.read_csv(DATA / "georgia_nat_bids.csv")
    raw = raw.rename(columns={"official_contract_id": "auction"})
    n = raw.groupby("auction")["relative_cost"].transform("size")
    raw = raw[n > 1]
    with_winner = bid_gaps(raw, "auction", "relative_cost")
    without_winner = bid_gaps(
        _drop_lowest(raw, "auction", "relative_cost"), "auction", "relative_cost"
    )
    return _stack(with_winner, without_winner, stata_float)

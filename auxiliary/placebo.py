"""Placebo checks for the Ohio screen result.

The Ohio file contains no auction in which the two lowest bids are tied,
although ties between the second- and third-lowest bids are common. These
helpers (1) quantify that gap and (2) simulate competitive auctions on Ohio's
price grid to show what the paper's screen reports with and without such ties.
"""

import numpy as np
import pandas as pd

from auxiliary.data import bid_gaps
from auxiliary.screen import run_screen

# Bids are in dollars per half-pint with four decimals (hundredths of a cent).
# Grid sizes below are in units of $0.0001.
GRIDS = np.array([50, 10, 5, 1])


def tie_counts(raw):
    """Ties between the two lowest bids vs between the 2nd and 3rd lowest."""
    rows = []
    for _, d in raw.groupby("contract_id"):
        b = np.sort(d["bid"].to_numpy())
        if len(b) >= 3:
            rows.append((b[0] == b[1], b[1] == b[2]))
    t = np.array(rows)
    return pd.Series(
        {
            "auctions with 3+ bids": len(t),
            "lowest two bids tied": int(t[:, 0].sum()),
            "2nd and 3rd lowest tied": int(t[:, 1].sum()),
        }
    )


def grid_shares(raw):
    """Share of bids whose coarsest grid is 0.5c, 0.1c, 0.05c or 0.01c."""
    b = np.rint(raw["bid"].to_numpy() * 1e4).astype(int)
    on = np.array([(b % g == 0).mean() for g in GRIDS])
    return np.diff(np.concatenate([[0.0], on]))  # exclusive shares, sum to 1


def simulate(raw, seed, drop_low_ties=False):
    """One placebo data set of competitive auctions shaped like Ohio's.

    Each simulated auction keeps a real auction's number of bids and average
    bid. Bids are that average plus independent draws of the real
    within-auction deviations, then rounded to a grid drawn with Ohio's
    empirical grid shares. Every bidder draws independently, so there is no
    collusion by construction. The lowest bidder wins; ties are broken at
    random. With ``drop_low_ties``, auctions whose two lowest bids tie are
    removed, mimicking what we observe in the Ohio file.
    """
    rng = np.random.default_rng(seed)
    size = raw.groupby("contract_id")["bid"].transform("size")
    multi = raw[size >= 2]
    dev = (
        multi["bid"] - multi.groupby("contract_id")["bid"].transform("mean")
    ).to_numpy()
    shares = grid_shares(raw)
    auction = multi["contract_id"].to_numpy()
    mean = multi.groupby("contract_id")["bid"].transform("mean").to_numpy()
    bid = mean + rng.choice(dev, size=len(multi))
    grid = rng.choice(GRIDS, size=len(multi), p=shares) * 1e-4
    sim = pd.DataFrame(
        {"auction": auction, "bid": np.round(bid / grid) * grid * 100}  # cents
    )
    sim["bid"] = sim["bid"].round(2)
    sim["u"] = rng.random(len(sim))  # random tie-breaking
    sim = sim.sort_values(["auction", "bid", "u"])
    if drop_low_ties:
        first_two = sim.groupby("auction")["bid"].apply(
            lambda b: len(b) > 1 and b.iloc[0] == b.iloc[1]
        )
        sim = sim[~sim["auction"].map(first_two)]
    with_winner = bid_gaps(sim, "auction", "bid").assign(winning=1)
    losers = sim[sim.groupby("auction").cumcount() > 0]
    losers = losers[losers.groupby("auction")["bid"].transform("size") >= 2]
    without_winner = bid_gaps(losers, "auction", "bid").assign(winning=0)
    return pd.concat([with_winner, without_winner], ignore_index=True)


def placebo_screens(raw, reps=100, h=0.4):
    """Run the paper's screen on ``reps`` simulated data sets per scenario.

    Returns one row per (scenario, replication, bin).
    """
    out = []
    for drop in (False, True):
        label = "ties at the lowest bid removed" if drop else "all auctions kept"
        for r in range(reps):
            res = run_screen(simulate(raw, seed=r, drop_low_ties=drop), h)
            out.append(res.assign(scenario=label, rep=r))
    return pd.concat(out, ignore_index=True)

"""Unit tests for the bid-gap construction and the screen."""

import pandas as pd

from auxiliary.data import bid_gaps
from auxiliary.screen import grid, run_screen


def test_bid_gaps_toy_auction():
    df = pd.DataFrame({"a": [1, 1, 1], "b": [10.0, 12.0, 15.0]})
    out = bid_gaps(df, "a", "b").set_index("b")["difference_bid"]
    assert out[10.0] == -2.0  # lowest bid minus second lowest
    assert out[12.0] == 2.0
    assert out[15.0] == 5.0


def test_bid_gaps_tie_gives_zero():
    df = pd.DataFrame({"a": [1, 1], "b": [10.0, 10.0]})
    assert (bid_gaps(df, "a", "b")["difference_bid"] == 0).all()


def test_grid_has_eleven_bins():
    assert len(grid(0.03)) == 11


def test_screen_runs():
    d = pd.DataFrame(
        {"difference_bid": [-0.01, 0.0, 0.01, 0.02] * 5, "winning": [1, 0] * 10}
    )
    res = run_screen(d, 0.03)
    assert len(res) == 11

"""The complementary-bidding screen of Clark, Coviello and De Leverano (2025).

The screen compares the distribution of bid gaps (Delta) when the lowest
bidder is included with the distribution after removing it. Under
competition the two should look alike. Cover bids placed just above a
designated winner create a hole right around zero and extra mass further away.
"""

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import ks_2samp


def grid(h):
    """The paper's 11 bins on (-h, h): four of width h/5 on each side,
    (-w, 0), exactly 0, and (0, w). Returns (label, left edge, test) tuples."""
    w = h / 5
    out = []
    for i in range(4):
        a = -h + w * i
        out.append((f"({a:.3g},{a + w:.3g}]", a, lambda x, a=a: (x > a) & (x <= a + w)))
    out.append((f"({-w:.3g},0)", -w, lambda x: (x > -w) & (x < 0)))
    out.append(("0", 0.0, lambda x: x == 0))
    out.append((f"(0,{w:.3g})", w, lambda x: (x > 0) & (x < w)))
    for i in range(4):
        a = w * (i + 1)
        out.append(
            (f"[{a:.3g},{a + w:.3g})", a + w, lambda x, a=a: (x >= a) & (x < a + w))
        )
    return out


def trim(d, h):
    """Keep bid gaps strictly inside (-h, h), as the do-files do."""
    return d[(d["difference_bid"] > -h) & (d["difference_bid"] < h)].copy()


def run_screen(d, h, cluster=None, controls=""):
    """For each bin, regress 1{Delta in bin} on the ``winning`` dummy.

    Standard errors are heteroskedasticity-robust (HC1, Stata's ``robust``)
    unless ``cluster`` names a column to cluster on. ``controls`` is an
    optional formula term added to the regression, e.g. ``"C(n_bidders)"``.
    """
    formula = "y ~ winning" + (f" + {controls}" if controls else "")
    d = trim(d, h)
    rows = []
    for label, x, in_bin in grid(h):
        d["y"] = in_bin(d["difference_bid"]).astype(float)
        if cluster is None:
            fit = smf.ols(formula, d).fit(cov_type="HC1")
        else:
            fit = smf.ols(formula, d).fit(
                cov_type="cluster", cov_kwds={"groups": d[cluster]}
            )
        b, se = fit.params["winning"], fit.bse["winning"]
        rows.append(
            {
                "bin": label,
                "x": x,
                "beta": b,
                "se": se,
                "ci_low": b - 1.96 * se,
                "ci_high": b + 1.96 * se,
                "constant": fit.params["Intercept"],
                "n": int(fit.nobs),
            }
        )
    return pd.DataFrame(rows)


def ks_test(d, h, method="auto"):
    """Two-sample Kolmogorov-Smirnov test of Delta(with) vs Delta(without)."""
    d = trim(d, h)
    a = d.loc[d["winning"] == 1, "difference_bid"]
    b = d.loc[d["winning"] == 0, "difference_bid"]
    return ks_2samp(a, b, method=method)

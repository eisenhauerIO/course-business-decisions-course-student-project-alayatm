"""Auction-level collusion screens and a machine-learning cartel detector.

The features are the distributional screens used in the bid-rigging detection
literature (e.g. Huber and Imhof 2019): they describe the shape of the bids in
one auction and do not use firm identities, so a detector trained on them
could be applied to auctions where we do not know who is in a cartel.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCREEN_FEATURES = [
    "cv",
    "spread",
    "pct_gap",
    "rel_distance",
    "skewness",
    "kurtosis",
    "tie_share",
    "loser_tie",
]
# Auction-level analogues of the paper's screen: the winner's gap to the
# runner-up, and whether the two lowest losing bids are tied (the source of the
# paper's coefficient at Delta = 0).
PAPER_FEATURES = ["pct_gap", "loser_tie"]


def _screens(bids):
    b = np.sort(bids.to_numpy(dtype=float))
    n = len(b)
    losing = b[1:]
    sd_losing = losing.std(ddof=1) if n >= 3 else np.nan
    return pd.Series(
        {
            "n_bidders": n,
            # Coefficient of variation and spread: cover bids are often close
            # to each other, so cartels may compress the bid distribution.
            "cv": b.std(ddof=1) / b.mean(),
            "spread": (b[-1] - b[0]) / b[0],
            # Gap between the two lowest bids, the auction-level analogue of the
            # paper's Delta for the winner.
            "pct_gap": (b[1] - b[0]) / b[0],
            # Gap between the two lowest bids relative to the spread of the
            # losing bids (Imhof's "relative distance").
            "rel_distance": (b[1] - b[0]) / sd_losing if sd_losing > 0 else np.nan,
            "skewness": pd.Series(b).skew() if n >= 3 else np.nan,
            "kurtosis": pd.Series(b).kurt() if n >= 4 else np.nan,
            "tie_share": 1 - len(np.unique(b)) / n,
            "loser_tie": float(b[1] == b[2]) if n >= 3 else np.nan,
        }
    )


def auction_features(raw, bid="bid"):
    """One row per Ohio auction with 2+ bids: screens plus the cartel label.

    An auction is labelled ``cartel = 1`` when at least two of the three
    convicted Cincinnati dairies bid on it, so that complementary bidding
    between cartel members was possible. The number of bidders is kept as a
    column but is not used as a feature, because the label mechanically
    requires at least two bidders from the cartel.
    """
    # Count bids actually in the file: the reported number of bidders does
    # not always match the rows present.
    size = raw.groupby("contract_id")["bid"].transform("size")
    multi = raw[size >= 2]
    feats = multi.groupby("contract_id")[bid].apply(_screens).unstack()
    feats["cartel"] = (
        multi.groupby("contract_id")["is_cartel_firm"].sum().ge(2).astype(int)
    )
    feats["year"] = multi.groupby("contract_id")["year"].first()
    return feats


def models(seed=0):
    """Candidate detectors. Missing screens (e.g. kurtosis with 2 bids) are
    imputed with the median and flagged."""
    imp = SimpleImputer(strategy="median", add_indicator=True)
    return {
        "Logit, paper screen only": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
        "Logit, all screens": make_pipeline(
            imp, StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random forest, all screens": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=1
            ),
        ),
    }


def _features_for(name):
    return PAPER_FEATURES if "paper" in name else SCREEN_FEATURES


def cross_validated_scores(feats, seed=0, folds=5):
    """Out-of-sample ROC AUC and average precision from stratified K-fold CV."""
    y = feats["cartel"]
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    rows, preds = [], {}
    for name, model in models(seed).items():
        x = feats[_features_for(name)]
        p = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
        preds[name] = p
        rows.append(
            {
                "model": name,
                "ROC AUC": roc_auc_score(y, p),
                "Average precision": average_precision_score(y, p),
            }
        )
    rows.append(
        {"model": "Random guess", "ROC AUC": 0.5, "Average precision": y.mean()}
    )
    return pd.DataFrame(rows).set_index("model"), preds


def time_split_scores(feats, last_train_year=1986, seed=0):
    """Train on early years and test on later ones, as an auditor would."""
    train = feats[feats["year"] <= last_train_year]
    test = feats[feats["year"] > last_train_year]
    rows = []
    for name, model in models(seed).items():
        cols = _features_for(name)
        model.fit(train[cols], train["cartel"])
        p = model.predict_proba(test[cols])[:, 1]
        rows.append(
            {
                "model": name,
                "ROC AUC": roc_auc_score(test["cartel"], p),
                "Average precision": average_precision_score(test["cartel"], p),
            }
        )
    rows.append(
        {
            "model": "Random guess",
            "ROC AUC": 0.5,
            "Average precision": test["cartel"].mean(),
        }
    )
    return pd.DataFrame(rows).set_index("model")


def feature_importance(feats, seed=0):
    """Impurity-based feature importance from the random forest."""
    model = models(seed)["Random forest, all screens"]
    model.fit(feats[SCREEN_FEATURES], feats["cartel"])
    rf = model[-1]
    names = model[0].get_feature_names_out(SCREEN_FEATURES)
    return pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)

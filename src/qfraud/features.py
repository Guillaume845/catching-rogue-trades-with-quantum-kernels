"""Turning raw trade fields into numeric risk features.

These are the features we engineered on the real trades during the project
(hour of booking, booking delay, product duration, cross-border flag, ticket
edited by another user), plus two median-based normalisations that matter a lot in
practice: notional and maturity are compared to what is usual *for that
product*, not to the whole blotter, and a cross-border pair is scored by how
often it appears.

The featurizer is fitted on training trades only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .synthetic_trades import DESKS

FEATURE_NAMES = [
    "hour_sin",
    "hour_cos",
    "weekend",
    "notional_z",
    "maturity_z",
    "log_booking_delay",
    "modified_by_other",
    "editor_remote",
    "cross_border",
    "pair_rarity",
] + [f"desk_{d}" for d in DESKS]


class TradeFeaturizer:
    """Fit/transform trades into the feature matrix described above."""

    def fit(self, df: pd.DataFrame) -> "TradeFeaturizer":
        self.product_stats_ = {}
        for col in ("notional_eur", "maturity_days"):
            logs = np.log10(df[col].clip(lower=1.0))
            grouped = logs.groupby(df["product"])
            med = grouped.median()
            mad = grouped.apply(lambda s: np.median(np.abs(s - s.median())))
            self.product_stats_[col] = (med, mad.clip(lower=0.05))
        pairs = df["trader_country"] + "|" + df["portfolio_country"]
        self.pair_freq_ = pairs.value_counts(normalize=True)
        self.min_freq_ = 0.5 / len(df)
        return self

    def _robust_z(self, df: pd.DataFrame, col: str) -> np.ndarray:
        med, mad = self.product_stats_[col]
        logs = np.log10(df[col].clip(lower=1.0))
        m = df["product"].map(med).fillna(logs.median())
        s = df["product"].map(mad).fillna(0.3)
        return ((logs - m) / (1.4826 * s)).to_numpy()

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        hour = df["local_input_hour"].to_numpy()
        angle = 2 * np.pi * hour / 24.0
        pairs = df["trader_country"] + "|" + df["portfolio_country"]
        freq = pairs.map(self.pair_freq_).fillna(self.min_freq_).to_numpy()
        cols = [
            np.sin(angle),
            np.cos(angle),
            df["weekend"].to_numpy(float),
            self._robust_z(df, "notional_eur"),
            self._robust_z(df, "maturity_days"),
            np.log1p(df["booking_delay_days"].to_numpy(float)),
            df["modified_by_other"].to_numpy(float),
            df["editor_remote"].to_numpy(float),
            (df["trader_country"] != df["portfolio_country"]).to_numpy(float),
            -np.log10(freq),
        ]
        cols += [(df["desk"] == d).to_numpy(float) for d in DESKS]
        return np.column_stack(cols)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

"""A synthetic trading desk with labelled weak signals.

The real trades we worked on during the project had no labels, so we could
never say how many suspicious trades a model missed. This generator produces
trades with the same kind of fields (desk, product, notional, maturity, trade
and booking times, trader and portfolio locations, who last edited the
ticket), then injects the six families of weak signals we found by hand in
the real data:

    night_booking       booked in the middle of the trader's night
    absurd_maturity     maturity of 55 to 80 years on a product that never has it
    back_dated          booked months after the trade date
    third_party_edit    ticket edited by someone else, from another location
    extreme_notional    notional 30 to 300 times the usual size for the product
    rare_cross_border   trader and portfolio in two countries that never trade together

Each family is planted in an otherwise normal trade, so a model has to find a
single odd field among many ordinary ones. ``intensity`` in (0, 1] shrinks
the anomalies towards normal values to make the task harder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FAMILIES = (
    "night_booking",
    "absurd_maturity",
    "back_dated",
    "third_party_edit",
    "extreme_notional",
    "rare_cross_border",
)

FAMILY_LABELS = {
    "normal": "normal",
    "night_booking": "night booking",
    "absurd_maturity": "absurd maturity",
    "back_dated": "back-dated",
    "third_party_edit": "third-party edit",
    "extreme_notional": "extreme notional",
    "rare_cross_border": "rare cross-border",
}

# UTC offsets in hours (winter time is enough here).
COUNTRIES = {
    "France": 1.0,
    "United Kingdom": 0.0,
    "United States": -5.0,
    "India": 5.5,
    "Hong Kong": 8.0,
    "Portugal": 0.0,
}

# desk -> (portfolio countries with weights, products)
# product -> (log10 notional mean, log10 notional std, maturity sampler)
DESKS = {
    "Equities": (
        {"France": 0.35, "United Kingdom": 0.35, "United States": 0.2, "Hong Kong": 0.1},
        ["equity_option", "equity_swap", "prime_financing"],
    ),
    "Rates": (
        {"United Kingdom": 0.45, "France": 0.3, "United States": 0.25},
        ["irs", "bond", "repo"],
    ),
    "Credit": (
        {"United Kingdom": 0.4, "United States": 0.35, "France": 0.25},
        ["cds", "credit_bond", "credit_financing"],
    ),
    "FX": (
        {"United Kingdom": 0.4, "Hong Kong": 0.3, "United States": 0.3},
        ["fx_spot", "fx_forward"],
    ),
    "Treasury": (
        {"France": 0.7, "Portugal": 0.3},
        ["deposit", "treasury_bill"],
    ),
}
DESK_WEIGHTS = {"Equities": 0.28, "Rates": 0.24, "Credit": 0.18, "FX": 0.2, "Treasury": 0.1}

PRODUCTS = {
    # name: (log10 notional mean, std, maturity (low, high) in days, log-uniform)
    "equity_option": (6.3, 0.45, (20, 730)),
    "equity_swap": (6.8, 0.4, (90, 1100)),
    "prime_financing": (6.6, 0.5, (1, 365)),
    "irs": (7.4, 0.45, (365, 10950)),
    "bond": (6.9, 0.4, (180, 3650)),
    "repo": (7.6, 0.4, (1, 90)),
    "cds": (7.0, 0.35, (365, 3650)),
    "credit_bond": (6.7, 0.4, (365, 3650)),
    "credit_financing": (7.1, 0.45, (30, 730)),
    "fx_spot": (6.2, 0.5, (2, 2)),
    "fx_forward": (6.6, 0.45, (7, 365)),
    "deposit": (7.3, 0.4, (1, 365)),
    "treasury_bill": (7.0, 0.35, (28, 365)),
}

# Legitimate cross-border pairs (trader country, portfolio country): offshore
# support centres and regional hubs. Any other cross-border pair is rare.
LEGIT_CROSS_BORDER = [
    ("Portugal", "France"),
    ("Portugal", "United Kingdom"),
    ("India", "United Kingdom"),
    ("India", "France"),
    ("United Kingdom", "France"),
]


@dataclass
class TradeConfig:
    """Knobs of the generator."""

    n_trades: int = 3000
    anomaly_rate: float = 0.03
    intensity: float = 1.0
    legit_cross_border: float = 0.07
    legit_edit_rate: float = 0.04
    seed: int = 0


def _weighted_choice(rng: np.random.Generator, options: dict, size: int) -> np.ndarray:
    keys = list(options)
    p = np.array([options[k] for k in keys], dtype=float)
    return rng.choice(keys, size=size, p=p / p.sum())


def _log_uniform(rng: np.random.Generator, low: float, high: float, size: int) -> np.ndarray:
    if low == high:
        return np.full(size, float(low))
    return np.exp(rng.uniform(np.log(low), np.log(high), size))


def _normal_trades(cfg: TradeConfig, n: int, rng: np.random.Generator) -> pd.DataFrame:
    desk = _weighted_choice(rng, DESK_WEIGHTS, n)
    portfolio_country = np.empty(n, dtype=object)
    product = np.empty(n, dtype=object)
    for d, (countries, products) in DESKS.items():
        m = desk == d
        portfolio_country[m] = _weighted_choice(rng, countries, m.sum())
        product[m] = rng.choice(products, size=m.sum())

    # Trader location: same as the portfolio, except for legitimate hubs.
    trader_country = portfolio_country.copy()
    cross = rng.random(n) < cfg.legit_cross_border
    for i in np.where(cross)[0]:
        options = [a for a, b in LEGIT_CROSS_BORDER if b == portfolio_country[i]]
        if options:
            trader_country[i] = rng.choice(options)

    # Booking time in the trader's local time: office hours, a few late ones.
    local_hour = np.clip(rng.normal(11.0, 2.3, n), 7.0, 20.5)
    late = rng.random(n) < 0.02
    local_hour[late] = rng.uniform(20.5, 22.5, late.sum())
    weekend = rng.random(n) < 0.01

    notional = np.empty(n)
    maturity = np.empty(n)
    for p, (mu, sd, (lo, hi)) in PRODUCTS.items():
        m = product == p
        notional[m] = 10 ** rng.normal(mu, sd, m.sum())
        maturity[m] = _log_uniform(rng, lo, hi, m.sum())

    delay = np.zeros(n)
    r = rng.random(n)
    delay[r > 0.86] = rng.integers(1, 3, (r > 0.86).sum())
    delay[r > 0.985] = rng.integers(3, 8, (r > 0.985).sum())

    edited = rng.random(n) < cfg.legit_edit_rate
    editor_remote = edited & (rng.random(n) < 0.08)

    return pd.DataFrame(
        {
            "desk": desk,
            "product": product,
            "portfolio_country": portfolio_country,
            "trader_country": trader_country,
            "local_input_hour": local_hour,
            "weekend": weekend.astype(int),
            "notional_eur": notional,
            "maturity_days": np.round(maturity),
            "booking_delay_days": delay,
            "modified_by_other": edited.astype(int),
            "editor_remote": editor_remote.astype(int),
        }
    )


def _inject(df: pd.DataFrame, idx: np.ndarray, family: str, intensity: float, rng: np.random.Generator) -> None:
    """Turn the rows ``idx`` of ``df`` into anomalies of the given family."""
    k = len(idx)
    t = intensity
    if family == "night_booking":
        # 0h to 5h local time, pulled back towards the evening when t < 1.
        hour = rng.uniform(0.5, 5.0, k)
        df.loc[idx, "local_input_hour"] = (1 - t) * 21.0 + t * hour
    elif family == "absurd_maturity":
        target = rng.uniform(20000, 29000, k)
        usual = df.loc[idx, "maturity_days"].to_numpy()
        df.loc[idx, "maturity_days"] = np.round(np.exp((1 - t) * np.log(usual) + t * np.log(target)))
    elif family == "back_dated":
        df.loc[idx, "booking_delay_days"] = np.round((1 - t) * 3 + t * rng.uniform(60, 480, k))
    elif family == "third_party_edit":
        df.loc[idx, "modified_by_other"] = 1
        df.loc[idx, "editor_remote"] = (rng.random(k) < max(t, 0.05)).astype(int)
    elif family == "extreme_notional":
        factor = 10 ** (t * rng.uniform(np.log10(30), np.log10(300), k))
        df.loc[idx, "notional_eur"] = df.loc[idx, "notional_eur"].to_numpy() * factor
    elif family == "rare_cross_border":
        legit = set(LEGIT_CROSS_BORDER)
        for i in idx:
            home = df.at[i, "portfolio_country"]
            options = [c for c in COUNTRIES if c != home and (c, home) not in legit]
            df.at[i, "trader_country"] = rng.choice(options)
    else:
        raise ValueError(family)


def generate_trades(cfg: TradeConfig | None = None, **overrides) -> pd.DataFrame:
    """Generate a labelled synthetic trade blotter.

    Returns a DataFrame with the trade fields plus two label columns,
    ``family`` (``"normal"`` or one of :data:`FAMILIES`) and ``is_anomaly``.
    Labels are only ever used for evaluation, never for training the
    unsupervised detectors.
    """
    cfg = cfg or TradeConfig()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    rng = np.random.default_rng(cfg.seed)

    df = _normal_trades(cfg, cfg.n_trades, rng)
    df["family"] = "normal"

    n_anom = int(round(cfg.anomaly_rate * cfg.n_trades))
    anomalous = rng.choice(cfg.n_trades, size=n_anom, replace=False)
    fam = np.array([FAMILIES[i % len(FAMILIES)] for i in range(n_anom)])
    rng.shuffle(fam)
    for family in FAMILIES:
        idx = anomalous[fam == family]
        _inject(df, idx, family, cfg.intensity, rng)
        df.loc[idx, "family"] = family

    df["is_anomaly"] = (df["family"] != "normal").astype(int)
    df.insert(0, "trade_id", np.arange(cfg.n_trades))
    return df

"""Generate a labelled synthetic transaction history with a consistent running balance."""

import random
import string
from datetime import date, timedelta

import pandas as pd

from statements.synth.merchants import BY_KEY, COMPANIES, LOCATIONS, MERCHANTS, MONTHLY, NAMES

COLUMNS = ["date", "description", "amount", "direction", "balance", "category", "merchant"]
DAILY_TX_MEAN = 2.2  # average variable transactions per day


def _ref(rng: random.Random) -> str:
    n = rng.choice((4, 6, 8))
    return "".join(rng.choices(string.ascii_uppercase + string.digits, k=n))


def _describe(rng: random.Random, key: str, company: str) -> str:
    tpl = rng.choice(BY_KEY[key].templates)
    text = tpl.format(ref=_ref(rng), loc=rng.choice(LOCATIONS), name=rng.choice(NAMES), co=company)
    return text[:40]  # banks truncate descriptions, so we do too


def _amount(rng: random.Random, key: str) -> float:
    lo, hi = BY_KEY[key].amount
    return round(rng.uniform(lo, hi), 2)


def generate(
    months: int = 12, seed: int = 7, start: date = date(2025, 1, 1), opening_balance: float = 2500.0
) -> pd.DataFrame:
    """Return one row per transaction, oldest first.

    balance is the running balance after each row, so the parser's reconciliation
    check can be tested against it.
    """
    rng = random.Random(seed)
    company = rng.choice(COMPANIES)
    variable = [m for m in MERCHANTS if m.weight > 0]
    weights = [m.weight for m in variable]

    end = _add_months(start, months)
    rows: list[tuple[date, str]] = []  # (date, merchant key)
    day = start
    while day < end:
        for key, dom in MONTHLY:
            if day.day == dom:
                rows.append((day, key))
        n = _poisson(rng, DAILY_TX_MEAN)
        rows.extend((day, rng.choices(variable, weights)[0].key) for _ in range(n))
        day += timedelta(days=1)

    out, balance = [], opening_balance
    for d, key in rows:
        m = BY_KEY[key]
        amt = _amount(rng, key)
        if m.direction == "DR" and balance - amt < 50:
            continue  # skip spending the account can't afford, like a real person would
        balance = round(balance + amt if m.direction == "CR" else balance - amt, 2)
        out.append((d, _describe(rng, key, company), amt, m.direction, balance, m.category, key))
    return pd.DataFrame(out, columns=COLUMNS)


def _poisson(rng: random.Random, lam: float) -> int:
    # Knuth's method; fine for small lambda and keeps us on the stdlib RNG
    import math

    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return date(d.year + y, m + 1, 1)

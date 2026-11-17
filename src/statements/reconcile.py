"""Running-balance check: previous balance +/- amount must equal the printed balance."""

import pandas as pd

TOLERANCE = 0.005  # half a sen, absorbs float rounding


def reconcile(df: pd.DataFrame, opening_balance: float | None) -> pd.DataFrame:
    """Return a copy with `expected_balance` and `reconciles` columns.

    The expected balance for a row is built from the previous *printed* balance, so one
    bad row is flagged on its own instead of breaking every row after it.
    If the opening balance is unknown, the first row is trusted.
    """
    out = df.copy()
    signed = out.amount.where(out.direction == "CR", -out.amount)
    prev = out.balance.shift(1)
    if len(out):
        prev.iloc[0] = (
            opening_balance
            if opening_balance is not None
            else (out.balance.iloc[0] - signed.iloc[0])
        )
    out["expected_balance"] = (prev + signed).round(2)
    out["reconciles"] = (out.expected_balance - out.balance).abs() < TOLERANCE
    return out


def closing_matches(df: pd.DataFrame, closing_balance: float | None) -> bool | None:
    if closing_balance is None or df.empty:
        return None
    return bool(abs(df.balance.iloc[-1] - closing_balance) < TOLERANCE)

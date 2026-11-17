"""Contract every bank adapter follows. Adding a bank = one new file implementing this."""

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

TX_COLUMNS = ["date", "description", "amount", "direction", "balance"]


@dataclass
class Statement:
    bank: str
    opening_balance: float | None
    closing_balance: float | None
    transactions: pd.DataFrame  # columns: TX_COLUMNS


class BankAdapter(Protocol):
    name: str

    def detect(self, text: str) -> bool:
        """True if this adapter recognises the first page's text."""

    def parse(self, pages: list[str]) -> Statement:
        """Turn the text of every page into a Statement."""


def to_float(s: str) -> float:
    return float(s.replace(",", ""))

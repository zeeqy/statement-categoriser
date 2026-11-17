"""Entry point: PDF path -> reconciled transactions."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pdfplumber

from statements.adapters import ADAPTERS
from statements.reconcile import closing_matches, reconcile


class ParseError(RuntimeError):
    pass


@dataclass
class ParseResult:
    bank: str
    opening_balance: float | None
    closing_balance: float | None
    transactions: pd.DataFrame  # TX_COLUMNS + expected_balance, reconciles
    closing_ok: bool | None

    @property
    def failed_rows(self) -> pd.DataFrame:
        return self.transactions[~self.transactions.reconciles]


def read_pages(path: Path) -> list[str]:
    with pdfplumber.open(path) as pdf:
        return [p.extract_text() or "" for p in pdf.pages]


def parse(path: str | Path, bank: str | None = None) -> ParseResult:
    pages = read_pages(Path(path))
    if not any(p.strip() for p in pages):
        raise ParseError("No text layer found. This looks like a scanned PDF and needs OCR.")
    if bank:
        adapter = ADAPTERS[bank]
    else:
        adapter = next((a for a in ADAPTERS.values() if a.detect(pages[0])), None)
        if adapter is None:
            raise ParseError(f"Unknown statement layout. Supported: {', '.join(ADAPTERS)}")
    st = adapter.parse(pages)
    tx = reconcile(st.transactions, st.opening_balance)
    return ParseResult(
        st.bank, st.opening_balance, st.closing_balance, tx, closing_matches(tx, st.closing_balance)
    )

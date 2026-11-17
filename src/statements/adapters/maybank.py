"""Maybank savings / current account statement (text PDF).

Row shape:  DD/MM/YY  DESCRIPTION ...  1,234.56+  9,876.54
- amount has a trailing + (credit) or - (debit)
- balance may have a trailing - when overdrawn
- description can wrap onto following lines that have no date
"""

import re
from datetime import datetime

import pandas as pd

from statements.adapters.base import TX_COLUMNS, Statement, to_float

ROW = re.compile(
    r"^(?P<date>\d{2}/\d{2}/\d{2})\s+(?P<desc>.*?)\s+"
    r"(?P<amt>[\d,]+\.\d{2})(?P<sign>[+-])\s+(?P<bal>[\d,]+\.\d{2})(?P<neg>-?)$"
)
OPEN = re.compile(r"BEGINNING BALANCE\s+([\d,]+\.\d{2})(-?)$")
CLOSE = re.compile(r"ENDING BALANCE\s*:?\s+([\d,]+\.\d{2})(-?)$")
# Page furniture that is never part of a description
SKIP = re.compile(
    r"^(ENTRY DATE|SYNTHETIC TEST|SAVINGS ACCOUNT|CURRENT ACCOUNT|ACCOUNT NUMBER|"
    r"STATEMENT DATE|PAGE \d|MALAYAN BANKING|.*PAGE \d+$)"
)


def _signed(num: str, neg: str) -> float:
    return -to_float(num) if neg else to_float(num)


class MaybankAdapter:
    name = "maybank"

    def detect(self, text: str) -> bool:
        t = text.upper()
        return "ENTRY DATE" in t and "TRANSACTION DESCRIPTION" in t

    def parse(self, pages: list[str]) -> Statement:
        rows: list[dict] = []
        opening = closing = None
        for page in pages:
            for raw in page.splitlines():
                line = raw.strip()
                if not line:
                    continue
                if m := OPEN.search(line):
                    opening = opening if opening is not None else _signed(*m.groups())
                    continue
                if m := CLOSE.search(line):
                    closing = _signed(*m.groups())
                    continue
                if m := ROW.match(line):
                    rows.append(
                        {
                            "date": datetime.strptime(m["date"], "%d/%m/%y").date(),
                            "description": m["desc"],
                            "amount": to_float(m["amt"]),
                            "direction": "CR" if m["sign"] == "+" else "DR",
                            "balance": _signed(m["bal"], m["neg"]),
                        }
                    )
                    continue
                if rows and not SKIP.match(line):
                    rows[-1]["description"] += " " + line  # wrapped description
        df = pd.DataFrame(rows, columns=TX_COLUMNS)
        return Statement(self.name, opening, closing, df)

"""Keyword rules baseline.

Written the way a developer would from general Malaysian knowledge, not copied from the
synthetic merchant catalogue, so it misses some merchants on purpose (e.g. parent company
names like GERBANG ALAF for McDonald's). First matching rule wins, so order matters.
"""

import re

import numpy as np
import pandas as pd

RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "income",
        (
            "SALARY",
            "PAYROLL",
            "BONUS",
            "INCENTIVE",
            "TAX REFUND",
            "PROFIT PAID",
            "INTEREST CREDIT",
            "DIVIDEND",
        ),
    ),
    (
        "transfers",
        (
            "DUITNOW",
            "IBG",
            "INSTANT TRF",
            "TRANSFER",
            "TNG EWALLET",
            "TOUCH N GO EWALLET",
            "TNG DIGITAL",
            "SHOPEEPAY",
            "RELOAD",
            "TOPUP",
        ),
    ),
    (
        "food",
        (
            "GRABFOOD",
            "GRAB* FOOD",
            "FOODPANDA",
            "MCDONALD",
            "KFC",
            "RESTORAN",
            "REST ",
            "NASI",
            "MAMAK",
            "TEALIVE",
            "ZUS",
            "STARBUCKS",
            "COFFEE",
            "KOPITIAM",
        ),
    ),
    (
        "groceries",
        (
            "SPEEDMART",
            "SPEED MART",
            "MYDIN",
            "LOTUS",
            "JAYA GROCER",
            "JAYAGROCER",
            "AEON BIG",
            "GIANT",
            "TF VALUE",
            "ECONSAVE",
        ),
    ),
    (
        "transport",
        (
            "GRAB* RIDE",
            "GRABCAR",
            "PETRONAS",
            "SHELL",
            "CALTEX",
            "BHP",
            "RAPIDKL",
            "PRASARANA",
            "TOLL",
            "PARKING",
            "MRT",
            "LRT",
        ),
    ),
    (
        "bills",
        (
            "TNB",
            "TENAGA",
            "AIR SELANGOR",
            "SYABAS",
            "UNIFI",
            "MAXIS",
            "CELCOM",
            "DIGI",
            "ASTRO",
            "JOMPAY",
            "INSURANCE",
            "TAKAFUL",
            "PREMIUM",
        ),
    ),
    (
        "entertainment",
        ("NETFLIX", "SPOTIFY", "GSC", "TGV", "CINEMA", "STEAM", "ROBLOX", "DISNEY", "YOUTUBE"),
    ),
    (
        "health",
        ("WATSON", "GUARDIAN", "KLINIK", "CLINIC", "HOSPITAL", "FARMASI", "PHARMACY", "FITNESS"),
    ),
    ("education", ("UITM", "UNIVERSITI", "PTPTN", "UDEMY", "COURSERA", "POPULAR BOOK", "YURAN")),
    ("shopping", ("SHOPEE", "LAZADA", "ZALORA", "UNIQLO", "MR DIY", "MR. D.I.Y", "IKEA")),
    ("other", ("ATM", "CASH WDL", "SERVICE CHARGE", "FEE", "ZAKAT")),
]
_COMPILED = [(cat, re.compile("|".join(re.escape(k) for k in kws))) for cat, kws in RULES]


def rule_category(direction: str, description: str) -> str | None:
    d = description.upper()
    for cat, pat in _COMPILED:
        if pat.search(d):
            return cat
    return "transfers" if direction == "CR" else None


class RulesCategoriser:
    name = "rules"

    def fit(self, df: pd.DataFrame, y=None) -> "RulesCategoriser":
        return self  # nothing to learn

    def match(self, df: pd.DataFrame) -> list[str | None]:
        return [rule_category(a, b) for a, b in zip(df.direction, df.description, strict=True)]

    def predict_with_conf(self, df: pd.DataFrame):
        m = self.match(df)
        labels = [x or "other" for x in m]
        conf = np.array([1.0 if x else 0.0 for x in m])
        return labels, conf

    def predict(self, df: pd.DataFrame) -> list[str]:
        return self.predict_with_conf(df)[0]

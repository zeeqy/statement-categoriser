"""Render synthetic transactions as a statement PDF in the Maybank savings layout.

The layout copies the structure the parser has to handle (column order, DD/MM/YY dates,
trailing +/- on amounts, wrapped descriptions, repeated page headers, beginning and
ending balance rows). It carries no bank logo and is stamped as synthetic on every page.
"""

import textwrap
from pathlib import Path

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

WRAP = 24  # description characters per line; long ones continue on the next line
ROW_H = 11
TOP, BOTTOM = 700, 70


def money(x: float) -> str:
    return f"{x:,.2f}"


def render_maybank(
    df: pd.DataFrame, path: Path, opening_balance: float, account: str = "1640 1234 5678"
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=A4)
    period = f"{df.date.min():%d/%m/%y} - {df.date.max():%d/%m/%y}" if len(df) else ""
    page = 1
    y = _header(c, page, account, period)

    def line(date: str, desc: str, amount: str, balance: str) -> None:
        nonlocal y, page
        if y < BOTTOM:
            c.showPage()
            page += 1
            y = _header(c, page, account, period)
        c.drawString(40, y, date)
        c.drawString(100, y, desc)
        c.drawRightString(440, y, amount)
        c.drawRightString(555, y, balance)
        y -= ROW_H

    line("", "BEGINNING BALANCE", "", money(opening_balance))
    for r in df.itertuples():
        parts = textwrap.wrap(r.description, WRAP) or [""]
        sign = "+" if r.direction == "CR" else "-"
        line(f"{pd.Timestamp(r.date):%d/%m/%y}", parts[0], money(r.amount) + sign, money(r.balance))
        for extra in parts[1:]:
            line("", extra, "", "")
    closing = df.balance.iloc[-1] if len(df) else opening_balance
    line("", "ENDING BALANCE :", "", money(closing))
    c.save()
    return path


def _header(c: canvas.Canvas, page: int, account: str, period: str) -> int:
    c.setFont("Helvetica-Bold", 9)
    c.drawString(40, 800, "SYNTHETIC TEST STATEMENT - NOT A REAL BANK DOCUMENT")
    c.setFont("Helvetica", 8)
    c.drawString(40, 785, "SAVINGS ACCOUNT-i STATEMENT")
    c.drawString(40, 773, f"ACCOUNT NUMBER : {account}")
    c.drawString(40, 761, f"STATEMENT DATE : {period}")
    c.drawRightString(555, 785, f"PAGE {page}")
    c.setFont("Helvetica-Bold", 8)
    c.drawString(40, 725, "ENTRY DATE")
    c.drawString(100, 725, "TRANSACTION DESCRIPTION")
    c.drawRightString(440, 725, "TRANSACTION AMOUNT")
    c.drawRightString(555, 725, "STATEMENT BALANCE")
    c.setFont("Helvetica", 8)
    return TOP

import pandas as pd
import pytest
from reportlab.pdfgen import canvas

from statements.parser import ParseError, parse
from statements.reconcile import reconcile
from statements.synth.generator import generate
from statements.synth.render_pdf import render_maybank


@pytest.fixture(scope="module")
def roundtrip(tmp_path_factory):
    truth = generate(months=3, seed=11)  # ~200 rows, several pages
    pdf = render_maybank(truth, tmp_path_factory.mktemp("pdf") / "s.pdf", opening_balance=2500.0)
    return truth, parse(pdf)


def test_detects_maybank(roundtrip):
    assert roundtrip[1].bank == "maybank"


def test_roundtrip_matches_truth(roundtrip):
    truth, res = roundtrip
    tx = res.transactions
    assert len(tx) == len(truth)
    assert list(tx.description) == list(truth.description)  # wrapped lines rejoined
    assert list(tx.amount) == list(truth.amount)
    assert list(tx.direction) == list(truth.direction)
    assert list(tx.balance) == list(truth.balance)
    assert list(pd.to_datetime(tx.date)) == list(pd.to_datetime(truth.date))


def test_clean_statement_reconciles(roundtrip):
    _, res = roundtrip
    assert res.opening_balance == 2500.0
    assert res.failed_rows.empty
    assert res.closing_ok is True


def test_bad_row_is_flagged_alone():
    df = generate(months=1, seed=5)[["date", "description", "amount", "direction", "balance"]]
    df.loc[10, "amount"] += 1.00  # simulate a misread amount
    out = reconcile(df, 2500.0)
    assert list(out.index[~out.reconciles]) == [10]


def test_scanned_pdf_raises(tmp_path):
    p = tmp_path / "blank.pdf"
    c = canvas.Canvas(str(p))
    c.rect(50, 50, 100, 100)  # a page with graphics but no text, like a scan
    c.save()
    with pytest.raises(ParseError, match="OCR"):
        parse(p)

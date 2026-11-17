from statements import CATEGORIES
from statements.synth.generator import generate


def test_running_balance_reconciles():
    df = generate(months=3, seed=1)
    bal = 2500.0
    for row in df.itertuples():
        bal += row.amount if row.direction == "CR" else -row.amount
        assert round(bal, 2) == row.balance


def test_deterministic_with_seed():
    assert generate(months=2, seed=3).equals(generate(months=2, seed=3))


def test_all_categories_present_over_a_year():
    df = generate(months=12, seed=7)
    assert set(df.category) == set(CATEGORIES)


def test_salary_monthly_and_descriptions_truncated():
    df = generate(months=6, seed=2)
    assert (df.merchant == "salary").sum() == 6
    assert df.description.str.len().max() <= 40

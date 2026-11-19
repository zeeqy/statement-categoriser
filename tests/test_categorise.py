import numpy as np
import pandas as pd
import pytest

from statements import CATEGORIES
from statements.categorise.data import build_dataset, split_random, split_unseen_merchants
from statements.categorise.evaluate import pick_threshold
from statements.categorise.hybrid import HybridCategoriser, combine
from statements.categorise.llm import LLMCategoriser, _parse, estimate_claude_cost_per_1k
from statements.categorise.models import TfidfCategoriser
from statements.categorise.rules import RulesCategoriser, rule_category


def tx(*rows):
    return pd.DataFrame(rows, columns=["direction", "description", "amount"])


@pytest.fixture(scope="module")
def data():
    return build_dataset(personas=2, months=6)


@pytest.mark.parametrize(
    "direction,desc,cat",
    [
        ("DR", "99 SPEEDMART SHAH ALAM", "groceries"),
        ("DR", "GRABFOOD X1Y2", "food"),
        ("DR", "PETRONAS KLANG", "transport"),
        ("DR", "SHOPEEPAY TOPUP AB12", "transfers"),  # not shopping
        ("DR", "SHOPEE MALAYSIA 99AA", "shopping"),
        ("CR", "IBG CREDIT SALARY ACME SDN BHD", "income"),  # salary beats IBG
        ("CR", "SOMETHING UNKNOWN", "transfers"),  # unknown money in
    ],
)
def test_rules_known_cases(direction, desc, cat):
    assert rule_category(direction, desc) == cat


def test_rules_return_none_when_unsure():
    assert rule_category("DR", "XYZ TRADING 123") is None


def test_unseen_split_has_no_merchant_overlap(data):
    train, test = split_unseen_merchants(data)
    assert not set(train.merchant) & set(test.merchant)
    assert set(test.category) == set(CATEGORIES)  # every category is tested


def test_random_split_is_disjoint_and_stratified(data):
    train, test = split_random(data)
    assert not set(train.index) & set(test.index)
    assert set(test.category) == set(data.category)


def test_tfidf_learns_seen_merchants(data):
    train, test = split_random(data)
    m = TfidfCategoriser().fit(train, train.category)
    labels, conf = m.predict_with_conf(test)
    assert np.mean(np.array(labels) == test.category.to_numpy()) > 0.9
    assert ((conf > 0) & (conf <= 1)).all()


def test_combine_routes_by_source():
    labels, src = combine(
        rule_hits=["food", None, None],
        model_labels=["x", "groceries", "shopping"],
        model_conf=np.array([0.1, 0.95, 0.2]),
        llm_labels=["y", "z", "health"],
        threshold=0.8,
    )
    assert labels == ["food", "groceries", "health"]
    assert src == ["rules", "model", "llm"]


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.prompts = []

    def classify(self, prompt, usage):
        self.prompts.append(prompt)
        usage.input_tokens += 10
        return '{"category": "health"}'


def test_hybrid_only_calls_llm_for_unsure_rows(data):
    train, _ = split_random(data)
    fake = FakeBackend()
    h = HybridCategoriser(
        RulesCategoriser(), TfidfCategoriser(), LLMCategoriser(fake), threshold=0.99
    ).fit(train, train.category)
    test = tx(("DR", "99 SPEEDMART KLANG", 20.0), ("DR", "QWERTY ZXCV 0001", 5.0))
    labels, src = h.predict_with_source(test)
    assert src[0] == "rules"
    assert src[1] == "llm" and labels[1] == "health"
    assert len(fake.prompts) == 1


def test_llm_output_parsing_is_defensive():
    assert _parse('{"category": "Food"}') == "food"
    assert _parse("groceries") == "groceries"
    assert _parse('{"category": "crypto"}') == "other"
    assert _parse("not json at all") == "other"


def test_pick_threshold():
    conf = np.array([0.2, 0.5, 0.9, 0.95])
    correct = np.array([False, False, True, True])
    assert pick_threshold(conf, correct) == 0.6


def test_claude_cost_estimate_is_small_and_positive():
    est = estimate_claude_cost_per_1k(tx(("DR", "GRABFOOD X", 12.0)))
    assert 0 < est < 1  # a few cents per 1,000 rows at Haiku 5.5 prices

"""Validação da preparação dos dados e das regras extraídas da base do seminário."""

import math

import pandas as pd
import pytest

from src.mining import frequent_combinations, mine_itemsets, mine_rules
from src.preprocessing import (
    encode_transactions,
    load_transactions,
    parse_transactions,
    product_frequencies,
    product_order,
    transaction_summary,
)


@pytest.fixture(scope="module")
def prepared():
    original = load_transactions()
    transactions = parse_transactions(original)
    encoded = encode_transactions(original)
    return original, transactions, encoded


def rule_map(rules: pd.DataFrame) -> dict[tuple[frozenset[str], frozenset[str]], pd.Series]:
    return {(row.antecedents, row.consequents): row for row in rules.itertuples(index=False)}


def test_preparation_and_indicators(prepared):
    original, transactions, encoded = prepared
    assert original["id"].tolist() == [f"{number:03d}" for number in range(1, 11)]
    assert encoded.index.tolist() == original["id"].tolist()
    assert "id" not in encoded.columns
    assert all(dtype == bool for dtype in encoded.dtypes)
    assert encoded.shape == (10, 5)
    assert transaction_summary(transactions) == pytest.approx((10, 5, 2.2))
    assert int(encoded.to_numpy().sum()) == 22


def test_product_frequencies(prepared):
    _, transactions, encoded = prepared
    frequency = product_frequencies(encoded, product_order(transactions))
    assert frequency.to_dict() == {
        "Pão": 6, "Manteiga": 4, "Leite": 4, "Café": 4, "Açúcar": 4
    }


def test_frequent_itemsets_and_combinations(prepared):
    _, transactions, encoded = prepared
    itemsets = mine_itemsets(encoded, 0.30)
    assert len(itemsets) == 8
    assert itemsets["itemsets"].map(len).max() == 2
    combinations = frequent_combinations(itemsets, encoded, product_order(transactions))
    observed = {
        row.combinacao: (row.frequencia, row.suporte)
        for row in combinations.itertuples(index=False)
    }
    expected = {
        "Pão + Manteiga": (4, 0.40),
        "Pão + Leite": (3, 0.30),
        "Café + Açúcar": (3, 0.30),
    }
    assert observed.keys() == expected.keys()
    for name, (count, support) in expected.items():
        assert observed[name][0] == count
        assert observed[name][1] == pytest.approx(support)


def test_default_rules_and_metrics(prepared):
    _, _, encoded = prepared
    rules = mine_rules(mine_itemsets(encoded, 0.30), 0.60, 1.0)
    found = rule_map(rules)
    expected = {
        (frozenset(["Pão"]), frozenset(["Manteiga"])): (0.40, 4 / 6, 5 / 3),
        (frozenset(["Manteiga"]), frozenset(["Pão"])): (0.40, 1.0, 5 / 3),
        (frozenset(["Café"]), frozenset(["Açúcar"])): (0.30, 0.75, 1.875),
        (frozenset(["Açúcar"]), frozenset(["Café"])): (0.30, 0.75, 1.875),
        (frozenset(["Leite"]), frozenset(["Pão"])): (0.30, 0.75, 1.25),
    }
    assert found.keys() == expected.keys()
    for key, (support, confidence, lift) in expected.items():
        assert found[key].support == pytest.approx(support)
        assert found[key].confidence == pytest.approx(confidence)
        assert found[key].lift == pytest.approx(lift)
    assert (frozenset(["Pão"]), frozenset(["Leite"])) not in found


@pytest.mark.parametrize(
    ("support", "confidence", "expected"),
    [(0.30, 0.60, 5), (0.30, 0.80, 1), (0.40, 0.60, 2)],
)
def test_parameter_sensitivity(prepared, support, confidence, expected):
    _, _, encoded = prepared
    rules = mine_rules(mine_itemsets(encoded, support), confidence, 1.0)
    assert len(rules) == expected
    if confidence == 0.80:
        row = rules.iloc[0]
        assert row["antecedents"] == frozenset(["Manteiga"])
        assert row["consequents"] == frozenset(["Pão"])


def test_lift_limit_is_strict(prepared):
    _, _, encoded = prepared
    itemsets = mine_itemsets(encoded, 0.30)
    highest_lift = mine_rules(itemsets, 0.60, 1.0)["lift"].max()
    assert highest_lift == pytest.approx(1.875)
    assert len(mine_rules(itemsets, 0.60, highest_lift)) == 0
    assert len(mine_rules(itemsets, 0.60, math.nextafter(highest_lift, 0.0))) == 2


def test_no_frequent_itemsets_or_rules(prepared):
    _, _, encoded = prepared
    itemsets = mine_itemsets(encoded, 0.70)
    assert itemsets.empty
    assert mine_rules(itemsets, 0.60, 1.0).empty

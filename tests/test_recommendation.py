"""Validação da simulação com regras mineradas, sem recomendações fixas."""

import pytest

from src.mining import mine_itemsets, mine_rules
from src.preprocessing import encode_transactions, load_transactions
from src.recommendation import recommend


@pytest.fixture(scope="module")
def default_rules():
    encoded = encode_transactions(load_transactions())
    return mine_rules(mine_itemsets(encoded, 0.30), 0.60, 1.0)


@pytest.mark.parametrize(
    ("basket", "expected"),
    [
        (["Pão"], "Manteiga"),
        (["Manteiga"], "Pão"),
        (["Café"], "Açúcar"),
        (["Açúcar"], "Café"),
        (["Leite"], "Pão"),
    ],
)
def test_single_product_recommendations(default_rules, basket, expected):
    result = recommend(basket, default_rules)
    assert [item.product for item in result] == [expected]
    assert result[0].rules[0].antecedent == frozenset(basket)


@pytest.mark.parametrize("basket", [["Pão", "Manteiga"], ["Café", "Açúcar"]])
def test_no_additional_recommendation(default_rules, basket):
    assert recommend(basket, default_rules) == []


def test_empty_basket_and_no_valid_rules(default_rules):
    assert recommend([], default_rules) == []
    assert recommend(["Pão"], mine_rules(mine_itemsets(
        encode_transactions(load_transactions()), 0.70
    ), 0.60, 1.0)) == []


def test_selected_products_are_excluded(default_rules):
    result = recommend(["Pão", "Leite"], default_rules)
    assert [item.product for item in result] == ["Manteiga"]


def test_all_antecedent_products_required_and_duplicate_reasons_grouped():
    encoded = encode_transactions(load_transactions())
    rules = mine_rules(mine_itemsets(encoded, 0.10), 0.20, 0.0)
    only_bread = recommend(["Pão"], rules)
    bread_and_butter = recommend(["Pão", "Manteiga"], rules)
    assert "Café" not in [item.product for item in only_bread]
    assert "Café" in [item.product for item in bread_and_butter]
    assert all(item.product not in {"Pão", "Manteiga"} for item in bread_and_butter)
    assert len({item.product for item in bread_and_butter}) == len(bread_and_butter)
    milk = next(item for item in bread_and_butter if item.product == "Leite")
    assert len(milk.rules) > 1
    assert milk.rules[0].confidence >= milk.rules[1].confidence


def test_recommendations_follow_current_parameters(default_rules):
    encoded = encode_transactions(load_transactions())
    strict_rules = mine_rules(mine_itemsets(encoded, 0.30), 0.80, 1.0)
    assert recommend(["Pão"], strict_rules) == []
    assert [item.product for item in recommend(["Manteiga"], strict_rules)] == ["Pão"]

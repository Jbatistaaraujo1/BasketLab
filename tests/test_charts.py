"""Garante que a rede mantenha a semântica de regras com conjuntos."""

from src.charts import association_network
from src.mining import mine_itemsets, mine_rules
from src.preprocessing import encode_transactions, load_transactions, parse_transactions, product_order


def test_network_has_one_arrow_per_discovered_rule():
    source = load_transactions()
    order = product_order(parse_transactions(source))
    encoded = encode_transactions(source)
    rules = mine_rules(mine_itemsets(encoded, 0.30), 0.60, 1.0)
    figure, reciprocal = association_network(rules, order)
    assert len(figure.layout.annotations) == len(rules) == 5
    assert set(reciprocal) == {"Pão ↔ Manteiga", "Café ↔ Açúcar"}
    assert set(figure.data[-1].customdata) == set(order)


def test_compound_antecedent_is_a_single_node():
    source = load_transactions()
    order = product_order(parse_transactions(source))
    encoded = encode_transactions(source)
    rules = mine_rules(mine_itemsets(encoded, 0.10), 0.20, 0.0)
    figure, _ = association_network(rules, order)
    assert "Pão + Manteiga" in figure.data[-1].customdata
    assert len(figure.layout.annotations) == len(rules)
    edge_labels = [trace.hovertemplate for trace in figure.data[:-1]]
    assert any("Pão + Manteiga → Café" in label for label in edge_labels)
    assert not any("<b>Pão → Café</b>" in label for label in edge_labels)

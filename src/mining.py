"""Mineração de conjuntos frequentes e regras com Mlxtend."""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


RULE_COLUMNS = ["antecedents", "consequents", "support", "confidence", "lift"]


def mine_itemsets(encoded: pd.DataFrame, min_support: float = 0.30) -> pd.DataFrame:
    """Obtém conjuntos frequentes usando o Apriori da biblioteca Mlxtend."""
    if not 0 < min_support <= 1:
        raise ValueError("O suporte mínimo deve estar entre 0 (exclusivo) e 1.")
    return apriori(encoded, min_support=min_support, use_colnames=True)


def mine_rules(
    itemsets: pd.DataFrame,
    min_confidence: float = 0.60,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    """Gera regras e aplica o limite estrito de lift sem arredondamento."""
    if not 0 <= min_confidence <= 1:
        raise ValueError("A confiança mínima deve estar entre 0 e 1.")
    if itemsets.empty or not any(itemsets["itemsets"].map(len) >= 2):
        return pd.DataFrame(columns=RULE_COLUMNS)
    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules.loc[rules["lift"] > min_lift].copy()
    return rules.sort_values(["confidence", "lift", "support"], ascending=False).reset_index(drop=True)


def itemset_label(items: frozenset[str] | set[str], order: list[str] | None = None) -> str:
    """Cria um rótulo estável para uma combinação de produtos."""
    positions = {product: index for index, product in enumerate(order or [])}
    return " + ".join(sorted(items, key=lambda name: (positions.get(name, len(positions)), name)))


def frequent_combinations(
    itemsets: pd.DataFrame, encoded: pd.DataFrame, order: list[str]
) -> pd.DataFrame:
    """Calcula frequências inteiras diretamente da matriz para conjuntos de tamanho 2+."""
    rows = []
    positions = {product: index for index, product in enumerate(order)}
    for row in itemsets.itertuples(index=False):
        if len(row.itemsets) < 2:
            continue
        count = int(encoded.loc[:, list(row.itemsets)].all(axis=1).sum())
        rows.append({
            "combinacao": itemset_label(row.itemsets, order),
            "frequencia": count,
            "suporte": float(row.support),
            "_ordem": tuple(sorted(positions[product] for product in row.itemsets)),
        })
    sorted_rows = sorted(rows, key=lambda result: (-result["frequencia"], result["_ordem"]))
    return pd.DataFrame(sorted_rows, columns=["combinacao", "frequencia", "suporte"])

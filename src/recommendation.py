"""Recomendações baseadas exclusivamente nas regras de associação descobertas."""

from dataclasses import dataclass

import pandas as pd

from src.mining import itemset_label


@dataclass(frozen=True)
class RuleExplanation:
    antecedent: frozenset[str]
    consequent: frozenset[str]
    support: float
    confidence: float
    lift: float

    def label(self, order: list[str] | None = None) -> str:
        return f"{itemset_label(self.antecedent, order)} → {itemset_label(self.consequent, order)}"


@dataclass(frozen=True)
class Recommendation:
    product: str
    rules: tuple[RuleExplanation, ...]

    @property
    def confidence(self) -> float:
        return self.rules[0].confidence

    @property
    def lift(self) -> float:
        return self.rules[0].lift


def recommend(
    basket: set[str] | list[str], rules: pd.DataFrame
) -> list[Recommendation]:
    """Recomenda consequentes quando todo o antecedente está na cesta."""
    selected = set(basket)
    if not selected or rules.empty:
        return []

    grouped: dict[str, list[RuleExplanation]] = {}
    for row in rules.itertuples(index=False):
        if not row.antecedents.issubset(selected):
            continue
        explanation = RuleExplanation(
            antecedent=row.antecedents,
            consequent=row.consequents,
            support=float(row.support),
            confidence=float(row.confidence),
            lift=float(row.lift),
        )
        for product in row.consequents - selected:
            grouped.setdefault(product, []).append(explanation)

    results = []
    for product, explanations in grouped.items():
        explanations.sort(key=lambda rule: (-rule.confidence, -rule.lift))
        results.append(Recommendation(product, tuple(explanations)))
    return sorted(results, key=lambda result: (-result.confidence, -result.lift, result.product))

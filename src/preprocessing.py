"""Leitura e transformação das transações em uma matriz booleana."""

from pathlib import Path

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "transacoes.csv"


def load_transactions(path: Path = DATA_PATH) -> pd.DataFrame:
    """Lê o CSV sem perder os zeros à esquerda dos identificadores."""
    frame = pd.read_csv(path, dtype={"id": str, "produtos": str}, keep_default_na=False)
    if list(frame.columns) != ["id", "produtos"]:
        raise ValueError("O CSV deve conter as colunas 'id' e 'produtos'.")
    if frame.empty or frame["id"].duplicated().any() or (frame["id"] == "").any():
        raise ValueError("As transações precisam ter identificadores únicos e não vazios.")
    return frame


def parse_transactions(frame: pd.DataFrame) -> list[list[str]]:
    """Separa produtos e remove repetições dentro da mesma transação."""
    transactions = []
    for value in frame["produtos"]:
        products = list(dict.fromkeys(part.strip() for part in value.split("|")))
        if not products or any(not product for product in products):
            raise ValueError("Toda transação deve conter produtos não vazios.")
        transactions.append(products)
    return transactions


def product_order(transactions: list[list[str]]) -> list[str]:
    """Retorna produtos na ordem da primeira ocorrência na base."""
    return list(dict.fromkeys(product for basket in transactions for product in basket))


def encode_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Aplica o TransactionEncoder e mantém valores booleanos para o Apriori."""
    transactions = parse_transactions(frame)
    encoder = TransactionEncoder()
    matrix = encoder.fit(transactions).transform(transactions)
    return pd.DataFrame(matrix, columns=encoder.columns_, index=pd.Index(frame["id"], name="id"))


def product_frequencies(encoded: pd.DataFrame, order: list[str] | None = None) -> pd.Series:
    """Conta em quantas transações cada produto está presente."""
    frequencies = encoded.sum(axis=0).astype(int)
    positions = {product: index for index, product in enumerate(order or encoded.columns)}
    names = sorted(frequencies.index, key=lambda name: (-frequencies[name], positions.get(name, len(positions)), name))
    return frequencies.loc[names].rename("frequencia")


def transaction_summary(transactions: list[list[str]]) -> tuple[int, int, float]:
    """Calcula quantidade de transações, produtos e tamanho médio das cestas."""
    count = len(transactions)
    distinct = len(product_order(transactions))
    average = sum(len(basket) for basket in transactions) / count if count else 0.0
    return count, distinct, average

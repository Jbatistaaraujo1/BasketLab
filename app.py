"""Interface Streamlit do BasketLab."""

from html import escape

import pandas as pd
import streamlit as st

from src.charts import association_network, combinations_chart, frequency_chart
from src.mining import frequent_combinations, itemset_label, mine_itemsets, mine_rules
from src.preprocessing import (
    encode_transactions,
    load_transactions,
    parse_transactions,
    product_frequencies,
    product_order,
    transaction_summary,
)
from src.recommendation import recommend


DEFAULT_PARAMETERS = {"min_support": 30, "min_confidence": 60, "min_lift": 1.0}


def percent(value: float, places: int = 0) -> str:
    return f"{value:.{places}%}".replace(".", ",")


def decimal(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}".replace(".", ",")


def reset_parameters() -> None:
    for key, value in DEFAULT_PARAMETERS.items():
        st.session_state[key] = value


def clear_basket() -> None:
    st.session_state["basket"] = []


def _first_row_style(row: pd.Series) -> list[str]:
    color = "background-color: #F3F8F4" if row["ID"] == "001" else ""
    return [color] * len(row)


def _present_style(value: int) -> str:
    return "background-color: #E2EEE5; color: #173D2C; font-weight: 700" if value == 1 else ""


@st.cache_data
def prepared_data() -> tuple[pd.DataFrame, list[list[str]], pd.DataFrame]:
    original = load_transactions()
    transactions = parse_transactions(original)
    encoded = encode_transactions(original)
    return original, transactions, encoded


def _header() -> None:
    st.markdown(
        """<div style="border:1px solid #D9E7DC;border-radius:12px;background:#FFFFFF;
        padding:18px 24px;margin:4px 0 22px 0">
        <div style="font-size:2.3rem;font-weight:750;line-height:1.16;color:#173D2C">BasketLab</div>
        <div style="font-size:1.08rem;color:#476454;margin-top:7px">
        Mineração de dados e análise de cesta de compras</div></div>""",
        unsafe_allow_html=True,
    )


def _data_tab(original: pd.DataFrame, encoded: pd.DataFrame, order: list[str],
              count: int, distinct: int, average: float) -> None:
    st.subheader("Visão geral")
    metrics = st.columns(3, gap="medium")
    metrics[0].metric("Transações", count, border=True)
    metrics[1].metric("Produtos distintos", distinct, border=True)
    metrics[2].metric("Média de produtos distintos por transação", decimal(average, 1), border=True)

    left, right = st.columns([2, 3], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("#### Transações originais")
            display = original.assign(produtos=original["produtos"].str.replace("|", ", ", regex=False))
            display = display.rename(columns={"id": "ID", "produtos": "Produtos"})
            st.dataframe(
                display.style.apply(_first_row_style, axis=1),
                hide_index=True, width="stretch", height=410, row_height=34,
                column_config={"ID": st.column_config.TextColumn(width="small"),
                               "Produtos": st.column_config.TextColumn(width="large")},
            )
    with right:
        with st.container(border=True):
            st.markdown("#### Matriz binária")
            display = encoded.loc[:, order].astype(int).reset_index().rename(columns={"id": "ID"})
            styled = display.style.apply(_first_row_style, axis=1).map(_present_style, subset=order)
            st.dataframe(
                styled, hide_index=True, width="stretch", height=410, row_height=34,
                column_config={"ID": st.column_config.TextColumn(width="small")},
            )
            st.caption("1 = Produto presente | 0 = Produto ausente")
    st.caption("Cada linha representa uma transação. O ID identifica a cesta e não participa da mineração.")


def _chart_tab(frequency: pd.Series, combinations: pd.DataFrame,
               count: int, min_support: int) -> None:
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.markdown("### Frequência individual")
            st.caption("Quantidade de transações que contém cada produto.")
            st.plotly_chart(frequency_chart(frequency, count), width="stretch",
                            config={"displaylogo": False})
            maximum = int(frequency.iloc[0])
            leaders = frequency[frequency == maximum].index.tolist()
            if len(leaders) == 1:
                insight = (f"O {leaders[0].lower()} aparece em {maximum} das {count} transações, "
                           "sendo o produto mais frequente.")
            else:
                insight = (f"Maior frequência: {', '.join(leaders)} aparecem em "
                           f"{maximum} das {count} transações.")
            with st.container(border=True):
                st.markdown(insight)
    with right:
        with st.container(border=True):
            st.markdown("### Combinações frequentes")
            st.caption(f"Dois ou mais produtos · suporte mínimo de {min_support}%.")
            if combinations.empty:
                st.info("Nenhuma combinação atende ao suporte mínimo selecionado.")
            else:
                st.plotly_chart(combinations_chart(combinations, count), width="stretch",
                                config={"displaylogo": False})
                top = combinations.iloc[0]
                products = " e ".join(part.lower() for part in top["combinacao"].split(" + "))
                insight = (f"{products.capitalize()} formam a combinação mais frequente, "
                           f"aparecendo juntos em {int(top['frequencia'])} transações.")
                with st.container(border=True):
                    st.markdown(insight)


def _rule_tab_results(itemsets: pd.DataFrame, rules: pd.DataFrame,
                      order: list[str]) -> None:
    totals = st.columns(2, gap="medium")
    totals[0].metric("Conjuntos frequentes", len(itemsets), border=True)
    totals[1].metric("Regras válidas", len(rules), border=True)

    table_column, network_column = st.columns([11, 9], gap="medium")
    with table_column:
        with st.container(border=True):
            st.markdown("#### Regras descobertas")
            if rules.empty:
                st.info("Nenhuma regra atende aos parâmetros atuais. Ajuste os limites para explorar outras associações.")
            else:
                table = pd.DataFrame([
                    {
                        "Regra": f"{itemset_label(row.antecedents, order)} → {itemset_label(row.consequents, order)}",
                        "Suporte": percent(row.support),
                        "Confiança": percent(row.confidence, 2),
                        "Lift": decimal(row.lift),
                    }
                    for row in rules.itertuples(index=False)
                ])
                st.dataframe(table, hide_index=True, width="stretch")
    with network_column:
        with st.container(border=True):
            st.markdown("#### Rede de associações")
            if rules.empty:
                st.info("A rede aparecerá quando houver regras válidas.")
            else:
                network, reciprocal = association_network(rules, order)
                st.plotly_chart(network, width="stretch", config={"displaylogo": False})
                st.caption("As setas indicam a direção das regras de associação.")
                if reciprocal:
                    st.caption("Relações bidirecionais: " + "; ".join(reciprocal) + ".")


def _simulation_tab(order: list[str], rules: pd.DataFrame) -> None:
    st.subheader("Simulação de recomendações")
    st.caption(
        f"Parâmetros atuais: suporte ≥ {st.session_state.min_support}% · "
        f"confiança ≥ {st.session_state.min_confidence}% · "
        f"lift > {decimal(st.session_state.min_lift)}."
    )
    with st.container(border=True):
        st.markdown("#### Selecione os produtos")
        basket = st.pills("Produtos disponíveis", options=order, selection_mode="multi",
                          key="basket", width="stretch", label_visibility="collapsed")

    with st.container(border=True):
        summary, action = st.columns([4, 1], vertical_alignment="center")
        with summary:
            st.markdown("#### Cesta atual")
            st.markdown(f"**{len(basket)} produto{'s' if len(basket) != 1 else ''} selecionado{'s' if len(basket) != 1 else ''}**")
            if basket:
                chips = "".join(
                    '<span style="display:inline-block;background:#E2EEE5;border:1px solid #176B55;'
                    'border-radius:8px;padding:5px 11px;margin:4px 7px 4px 0;color:#173D2C">'
                    f"{escape(product)}</span>"
                    for product in basket
                )
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.write("Nenhum produto selecionado.")
        with action:
            st.button("Limpar cesta", key="clear_basket", on_click=clear_basket,
                      disabled=not basket, width="stretch")

    st.markdown("### Recomendações")
    if not basket:
        st.info("Selecione produtos para visualizar as recomendações geradas pelas regras de associação.")
        return
    recommendations = recommend(basket, rules)
    if not recommendations:
        st.info("Nenhuma recomendação adicional foi encontrada para os produtos e parâmetros selecionados.")
        return

    columns = st.columns(2, gap="medium")
    for index, result in enumerate(recommendations):
        with columns[index % 2]:
            with st.container(border=True):
                st.caption("Produto recomendado")
                st.markdown(f"### {result.product}")
                for explanation in result.rules:
                    st.markdown(f"**Regra: {explanation.label(order)}**")
                    measures = st.columns(3, gap="small")
                    measures[0].metric("Suporte", percent(explanation.support))
                    measures[1].metric("Confiança", percent(explanation.confidence, 2))
                    measures[2].metric("Lift", decimal(explanation.lift))


def main() -> None:
    st.set_page_config(page_title="BasketLab", page_icon="●", layout="wide",
                       initial_sidebar_state="collapsed")
    _header()
    original, transactions, encoded = prepared_data()
    order = product_order(transactions)
    frequency = product_frequencies(encoded, order)
    count, distinct, average = transaction_summary(transactions)

    for key, value in DEFAULT_PARAMETERS.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("basket", [])

    data_tab, chart_tab, rules_tab, simulation_tab = st.tabs(
        ["Dados", "Gráficos", "Regras de associação", "Simulação de recomendações"]
    )

    with rules_tab:
        with st.container(border=True):
            st.markdown("#### Parâmetros da mineração")
            controls = st.columns(3, gap="medium")
            with controls[0]:
                st.markdown(f"**{st.session_state.min_support}%**")
                st.slider("Suporte mínimo", min_value=5, max_value=100, step=5,
                          format="%d%%", key="min_support")
            with controls[1]:
                st.markdown(f"**{st.session_state.min_confidence}%**")
                st.slider("Confiança mínima", min_value=0, max_value=100, step=5,
                          format="%d%%", key="min_confidence")
            with controls[2]:
                st.markdown(f"**{decimal(st.session_state.min_lift)}**")
                st.number_input("Lift maior que", min_value=0.0, max_value=10.0,
                                step=0.05, format="%.2f", key="min_lift")
            st.button("Restaurar parâmetros padrão", key="reset_parameters",
                      on_click=reset_parameters)

    itemsets = mine_itemsets(encoded, st.session_state.min_support / 100)
    rules = mine_rules(itemsets, st.session_state.min_confidence / 100,
                       st.session_state.min_lift)
    combinations = frequent_combinations(itemsets, encoded, order)

    with data_tab:
        _data_tab(original, encoded, order, count, distinct, average)
    with chart_tab:
        _chart_tab(frequency, combinations, count, st.session_state.min_support)
    with rules_tab:
        _rule_tab_results(itemsets, rules, order)
    with simulation_tab:
        _simulation_tab(order, rules)


if __name__ == "__main__":
    main()

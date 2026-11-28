"""Gráficos interativos do painel acadêmico."""

from math import ceil

import pandas as pd
import plotly.graph_objects as go

from src.mining import itemset_label


DARK = "#173D2C"
GREEN = "#176B55"
LIGHT = "#E2EEE5"


def _base_layout(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=22, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color=DARK, size=14),
        showlegend=False,
    )
    return figure


def frequency_chart(frequencies: pd.Series, total_transactions: int) -> go.Figure:
    """Mostra a frequência de cada produto na ordem recebida."""
    maximum = int(frequencies.max()) if not frequencies.empty else 0
    colors = [DARK if value == maximum else GREEN for value in frequencies]
    figure = go.Figure(go.Bar(
        x=frequencies.index.tolist(),
        y=frequencies.tolist(),
        marker_color=colors,
        text=frequencies.tolist(),
        textposition="outside",
        textfont=dict(size=15, color=DARK),
        cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>Transações: %{y}<extra></extra>",
    ))
    _base_layout(figure)
    figure.update_layout(margin=dict(l=38, r=12, t=30, b=38), bargap=0.30)
    figure.update_yaxes(
        title="Transações", range=[0, max(total_transactions, maximum) * 1.12],
        dtick=1, gridcolor=LIGHT, zerolinecolor=LIGHT,
    )
    figure.update_xaxes(title=None, showgrid=False, tickfont=dict(size=13))
    return figure


def combinations_chart(combinations: pd.DataFrame, total_transactions: int) -> go.Figure:
    """Mostra contagem e suporte de cada combinação frequente."""
    labels = combinations["combinacao"].tolist()
    frequencies = combinations["frequencia"].tolist()
    supports = combinations["suporte"].tolist()
    figure = go.Figure(go.Bar(
        x=frequencies,
        y=labels,
        orientation="h",
        marker_color=GREEN,
        customdata=[[support * 100] for support in supports],
        text=[f"{count} transações · {support:.0%}" for count, support in zip(frequencies, supports)],
        textposition="outside",
        textfont=dict(size=13, color=DARK),
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Transações: %{x}<br>Suporte: %{customdata[0]:.1f}%<extra></extra>",
    ))
    _base_layout(figure)
    figure.update_layout(margin=dict(l=136, r=24, t=30, b=38), bargap=0.45)
    figure.update_xaxes(
        title="Transações em conjunto", dtick=2 if total_transactions >= 8 else 1,
        gridcolor=LIGHT, zerolinecolor=LIGHT,
        range=[0, max(total_transactions, max(frequencies, default=0)) * 1.13],
    )
    figure.update_yaxes(title=None, autorange="reversed", showgrid=False,
                        tickfont=dict(size=13), automargin=True)
    return figure


def _node_positions(
    nodes: list[frozenset[str]], order: list[str]
) -> tuple[dict[frozenset[str], tuple[float, float]], tuple[float, float], int]:
    """Usa o arranjo didático para produtos simples e uma grade para conjuntos."""
    preferred = {
        "Pão": (-1.05, 0.70),
        "Manteiga": (-0.18, 0.70),
        "Leite": (-1.05, -0.55),
        "Café": (1.03, 0.70),
        "Açúcar": (1.03, -0.55),
    }
    if all(len(node) == 1 and next(iter(node)) in preferred for node in nodes):
        return ({node: preferred[next(iter(node))] for node in nodes}, (-1.13, 1.13), 440)

    ordered = sorted(nodes, key=lambda node: (len(node), tuple(order.index(name) for name in order if name in node)))
    row_count = ceil(len(ordered) / 3)
    positions = {
        node: ((index % 3 - 1) * 1.22, (row_count - 1) * 0.48 - (index // 3) * 0.96)
        for index, node in enumerate(ordered)
    }
    vertical_limit = row_count * 0.48 + 0.42
    return positions, (-vertical_limit, vertical_limit), max(440, row_count * 112 + 60)


def association_network(rules: pd.DataFrame, order: list[str]) -> tuple[go.Figure, list[str]]:
    """Representa cada regra como uma seta entre conjuntos completos."""
    rows = list(rules.itertuples(index=False))
    nodes = list(dict.fromkeys(node for row in rows for node in (row.antecedents, row.consequents)))
    positions, y_range, height = _node_positions(nodes, order)
    directions = {(row.antecedents, row.consequents) for row in rows}
    reciprocal: set[frozenset[frozenset[str]]] = set()
    figure = go.Figure()

    for row in rows:
        source, target = row.antecedents, row.consequents
        start_x, start_y = positions[source]
        end_x, end_y = positions[target]
        dx, dy = end_x - start_x, end_y - start_y
        length = (dx * dx + dy * dy) ** 0.5
        uy = dy / length
        nx, ny = -uy, dx / length
        bend = 0.13 if (target, source) in directions else 0.0
        if bend:
            reciprocal.add(frozenset((source, target)))

        def point(t: float) -> tuple[float, float]:
            offset = 4 * bend * t * (1 - t)
            return (start_x + dx * t + nx * offset,
                    start_y + dy * t + ny * offset)

        boundary = 0.28
        start_t = boundary / length
        end_t = 1 - boundary / length
        arrow_start_t = end_t - min(0.11 / length, (end_t - start_t) / 3)
        curve = [point(start_t + (end_t - start_t) * index / 24) for index in range(25)]
        label = f"{itemset_label(source, order)} → {itemset_label(target, order)}"
        details = (
            f"<b>{label}</b><br>Suporte: {row.support:.1%}"
            f"<br>Confiança: {row.confidence:.1%}<br>Lift: {row.lift:.2f}"
        )
        figure.add_trace(go.Scatter(
            x=[xy[0] for xy in curve], y=[xy[1] for xy in curve],
            mode="lines", line=dict(color=GREEN, width=2.5),
            hovertemplate=details + "<extra></extra>", showlegend=False,
        ))
        arrow_start = point(arrow_start_t)
        arrow_end = point(end_t)
        figure.add_annotation(
            x=arrow_end[0], y=arrow_end[1], ax=arrow_start[0], ay=arrow_start[1],
            xref="x", yref="y", axref="x", ayref="y", text="", showarrow=True,
            arrowhead=3, arrowsize=1.5, arrowwidth=2.5, arrowcolor=GREEN,
        )

    labels = [itemset_label(node, order) for node in nodes]
    composite = any(len(node) > 1 for node in nodes)
    figure.add_trace(go.Scatter(
        x=[positions[node][0] for node in nodes],
        y=[positions[node][1] for node in nodes],
        mode="markers+text",
        text=[label.replace(" + ", "<br>+ ") for label in labels],
        textposition="middle center",
        textfont=dict(color=DARK, size=12 if composite else 14),
        marker=dict(color=LIGHT, size=84 if composite else 76,
                    line=dict(color=GREEN, width=2.5)),
        customdata=labels,
        hovertemplate="<b>%{customdata}</b><extra></extra>", showlegend=False,
    ))
    _base_layout(figure, height)
    figure.update_layout(margin=dict(l=20, r=20, t=20, b=20), dragmode=False)
    figure.update_xaxes(visible=False, range=[-1.58, 1.58], scaleanchor="y", scaleratio=1)
    figure.update_yaxes(visible=False, range=list(y_range))
    both = [" ↔ ".join(itemset_label(node, order) for node in sorted(
        pair, key=lambda node: tuple(order.index(name) for name in order if name in node)
    )) for pair in reciprocal]
    return figure, sorted(both)

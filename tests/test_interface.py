"""Fluxos principais da interface Streamlit após o refinamento visual."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _metric(test: AppTest, label: str) -> str:
    return next(item.value for item in test.metric if item.label == label)


def test_default_view_and_basket_workflow():
    app = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Dados", "Gráficos", "Regras de associação", "Simulação de recomendações"
    ]
    assert (_metric(app, "Transações"), _metric(app, "Produtos distintos"),
            _metric(app, "Média de produtos distintos por transação")) == ("10", "5", "2,2")
    assert (_metric(app, "Conjuntos frequentes"), _metric(app, "Regras válidas")) == ("8", "5")

    app.pills[0].set_value(["Pão", "Açúcar"]).run()
    recommended = [item.value for item in app.markdown
                   if item.value in ("### Café", "### Manteiga")]
    assert recommended == ["### Café", "### Manteiga"]
    app.button(key="clear_basket").click().run()
    assert app.pills[0].value == []
    assert any("Selecione produtos para visualizar as recomendações" in item.value
               for item in app.info)
    assert not app.exception


def test_parameter_changes_empty_state_and_reset():
    app = AppTest.from_file(APP_PATH, default_timeout=120).run()
    app.slider[1].set_value(80).run()
    assert _metric(app, "Regras válidas") == "1"
    app.slider[1].set_value(60).run()
    app.slider[0].set_value(40).run()
    assert _metric(app, "Regras válidas") == "2"
    assert any("suporte mínimo de 40%" in item.value for item in app.caption)
    assert any("suporte ≥ 40%" in item.value for item in app.caption)

    app.slider[0].set_value(70).run()
    assert _metric(app, "Regras válidas") == "0"
    assert any("Nenhuma combinação atende" in item.value for item in app.info)
    assert any("Nenhuma regra atende" in item.value for item in app.info)
    app.button(key="reset_parameters").click().run()
    assert (_metric(app, "Conjuntos frequentes"), _metric(app, "Regras válidas")) == ("8", "5")
    assert not app.exception

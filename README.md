# BasketLab

Painel acadêmico interativo para demonstrar mineração de dados e análise de cesta de compras. A aplicação acompanha o caminho das transações até as regras de associação e usa essas regras para simular recomendações. Não é uma loja virtual.

## Objetivo acadêmico

O BasketLab foi criado para um seminário sobre regras de associação. A base contém exatamente dez transações e permite observar como mudanças no suporte, na confiança e no lift alteram os conjuntos frequentes, as regras e as sugestões de produtos.

## Tecnologias

- **Python 3.12.4** para a aplicação e a lógica de análise;
- **Pandas** para leitura e organização dos dados;
- **Mlxtend** para `TransactionEncoder`, `apriori` e `association_rules`;
- **Plotly** para gráficos e rede interativos;
- **Streamlit** para a interface;
- **Pytest** para os testes automatizados.

## Estrutura

```text
BasketLab/
├── .streamlit/config.toml       # Tema da aplicação
├── data/transacoes.csv         # Dez transações da apresentação
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Leitura, preparação e indicadores
│   ├── mining.py               # Conjuntos frequentes e regras
│   ├── charts.py               # Gráficos Plotly
│   └── recommendation.py       # Sugestões a partir das regras
├── tests/
│   ├── test_mining.py
│   ├── test_recommendation.py
│   ├── test_charts.py
│   └── test_interface.py
├── app.py                      # Entrada do Streamlit
├── requirements.txt
├── README.md
└── .gitignore
```

## Instalação e execução local

Na pasta do projeto, com Python 3.12 disponível:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Se o `.venv` já existir, basta ativá-lo, instalar ou conferir as dependências e executar o último comando. Após a instalação, a aplicação funciona localmente sem internet. O navegador abre no endereço informado pelo Streamlit, em geral `http://localhost:8501`.

Para executar os testes:

```bash
source .venv/bin/activate
python -m pytest -q
```

## Funcionalidades

1. **Dados:** mostra os indicadores e, lado a lado, as dez transações e a matriz binária. O `TransactionEncoder` transforma cada cesta em colunas booleanas por produto. A interface exibe `0` e `1` na ordem dos slides e destaca discretamente os valores presentes; o identificador fica fora da mineração.
2. **Gráficos:** apresenta, em cartões lado a lado, a frequência individual e as combinações de pelo menos dois produtos que atendem ao suporte mínimo atual. Abaixo de cada gráfico há uma leitura calculada a partir dos dados. A frequência representa o número de transações, não a quantidade de unidades vendidas.
3. **Regras de associação:** permite alterar suporte mínimo, confiança mínima e limite de lift. O Apriori encontra conjuntos frequentes; `association_rules` gera as regras. A tabela e a rede ficam lado a lado. Cada seta liga o antecedente completo ao consequente completo, inclusive em regras com conjuntos de vários produtos. O lift deve ser **estritamente maior** que o limite. O botão restaura 30%, 60% e 1.
4. **Simulação de recomendações:** usa botões de seleção múltipla para montar uma cesta e sugere consequentes de regras cujos antecedentes estejam inteiramente presentes. A cesta pode ser limpa com um botão. Produtos já selecionados são excluídos. Quando várias regras sugerem o mesmo item, um cartão reúne todas as justificativas e suas métricas.

Os parâmetros da aba de regras também afetam o gráfico de combinações e as recomendações. As métricas são filtradas com precisão completa e arredondadas somente na apresentação.

## Métricas de associação

- **Suporte:** proporção de transações que contêm o conjunto de produtos. Para uma regra `A → B`, é a proporção de transações com `A` e `B`.
- **Confiança:** proporção das transações com `A` que também contêm `B`, isto é, `suporte(A ∪ B) / suporte(A)`.
- **Lift:** confiança da regra dividida pelo suporte de `B`. Um valor acima de 1 indica que `B` aparece com `A` mais frequentemente do que seria esperado pela frequência geral de `B`. O lift não demonstra causalidade.

## Resultados esperados com os parâmetros padrão

- **10 transações**, **5 produtos distintos** e média de **2,2 produtos distintos por transação**.
- Frequências: Pão 6; Manteiga, Leite, Café e Açúcar 4 cada.
- Combinações: Pão + Manteiga 4 (40%); Pão + Leite 3 (30%); Café + Açúcar 3 (30%). Não há conjunto de três ou mais produtos com suporte de 30%.
- **8 conjuntos frequentes** no total: cinco produtos individuais e três pares.
- **5 regras válidas:** Pão → Manteiga; Manteiga → Pão; Café → Açúcar; Açúcar → Café; Leite → Pão. A regra Pão → Leite fica fora porque sua confiança é 50%.
- Com confiança mínima de 80% e suporte de 30%, resta Manteiga → Pão. Com suporte de 40% e confiança de 60%, restam as duas direções entre Pão e Manteiga.

| Regra | Suporte | Confiança | Lift |
|---|---:|---:|---:|
| Pão → Manteiga | 40% | 66,67% | 1,6667 |
| Manteiga → Pão | 40% | 100% | 1,6667 |
| Café → Açúcar | 30% | 75% | 1,875 |
| Açúcar → Café | 30% | 75% | 1,875 |
| Leite → Pão | 30% | 75% | 1,25 |

Esses números servem para validar a aplicação. Os gráficos, as regras e as recomendações são calculados a partir do CSV durante a execução.

## Publicação no Streamlit Community Cloud

1. Envie os arquivos do projeto para um repositório no GitHub, incluindo `data/transacoes.csv`, `.streamlit/config.toml` e `requirements.txt`. O `.venv` deve permanecer fora do repositório.
2. No Streamlit Community Cloud, crie uma aplicação apontando para esse repositório, o ramo desejado e o arquivo de entrada `app.py`.
3. Após o deploy, confira as quatro abas e as cinco regras com os parâmetros padrão.

O projeto não requer banco de dados, credenciais, APIs externas ou serviços adicionais. A publicação não é feita automaticamente por este repositório.

## Roteiro breve para o seminário

1. Abra **Dados** e explique as dez cestas e a transformação em matriz binária.
2. Em **Gráficos**, identifique o produto mais frequente e os três pares com suporte de pelo menos 30%.
3. Em **Regras de associação**, leia uma regra e interprete suporte, confiança e lift. Mostre as setas nos dois sentidos para Pão e Manteiga e para Café e Açúcar.
4. Eleve a confiança para 80% e observe a redução para uma regra; depois restaure os parâmetros.
5. Em **Simulação de recomendações**, selecione Pão e mostre Manteiga como sugestão. Adicione Manteiga à cesta para mostrar que um produto já escolhido não é recomendado novamente.

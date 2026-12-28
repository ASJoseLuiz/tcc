# Classificação de hospitalização em casos de dengue (SINAN)

Etapa atual: processamento de dados. Requer [uv](https://docs.astral.sh/uv/).

```bash
# coloque DENGBR26.csv em data/raw/ e informe a data em que ele foi baixado
uv run tcc --data-download AAAA-MM-DD   # 1ª execução: congela o hash do arquivo
uv run tcc                              # demais execuções: exige o mesmo arquivo
```

## Fluxo

| Módulo | Responsabilidade | Seção do TCC |
|---|---|---|
| `cli.py` | linha de comando | – |
| `pipeline.py` | orquestra as etapas e grava as saídas | – |
| `config.py` | caminhos, parâmetros e listas de variáveis | 3 e 4 |
| `leitura.py` | lê o CSV e congela a versão (hash) | 3.1 |
| `limpeza.py` | padroniza campos e aplica os critérios de inclusão | 3.4 |
| `atributos.py` | cria atributos que não dependem dos dados | 3.2 |
| `divisao.py` | divisão 80/20 e divisão temporal | 4.4 |
| `validacao.py` | interrompe o processamento se a base for inválida | – |
| `exploratoria.py` | tabelas e figuras | 3.5 |
| `preprocessamento.py` | o que é ajustado só no treino; entrada da modelagem | 4.3 e 4.4 |

## Saídas

- `data/processed/base_analitica.parquet`: base de modelagem, com as partições
- `data/processed/base_todas_notificacoes.parquet`: sem excluir descartados (sensibilidade)
- `data/manifesto.json`: arquivo, hash, data do download e contagens (**versionar no git**)
- `reports/`: tabelas e figuras

## Notebooks

Análise descritiva, sem modelos. Rode o pipeline antes e abra com `uv run jupyter lab`.

- `notebooks/01_qualidade_dos_dados.ipynb`: preenchimento, códigos e seleção dos registros
- `notebooks/02_perfil_dos_casos.ipynb`: dicionário, perfil, local e tempo
- `notebooks/03_hospitalizacao.ipynb`: relação das variáveis com o desfecho

## Uso na modelagem

```python
from tcc.preprocessamento import carregar_dados, montar_pipeline

X, y = carregar_dados("treino")
pipe = montar_pipeline(modelo, balanceamento="smotenc", padronizar=True)
```

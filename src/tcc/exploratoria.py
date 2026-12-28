"""Análise exploratória (Seção 3.5)."""

from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats.contingency import association

from tcc import config

# Categoria de referência das razões de chances
REFERENCIAS = {
    "sexo": "feminino", "gestante": "nao_gestante", "raca_cor": "branca",
    "escolaridade": "medio_completo", "regiao": "Sudeste", "uf": "SP",
    "faixa_etaria": "15-29",
}


def _categoricas(base: pd.DataFrame) -> list[str]:
    alarmes = [c for c in base.columns if c.startswith("alarme_")]
    return [*config.CATEGORICAS, "faixa_etaria", *alarmes]


def completude(base: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for coluna in [*config.PREDITORES, *(c for c in base if c.startswith("alarme_"))]:
        valido = base[coluna].notna()
        if coluna not in config.NUMERICAS:
            valido &= base[coluna] != "nao_informado"
        linhas.append({"variavel": coluna, "completude": valido.mean()})
    return pd.DataFrame(linhas).sort_values("completude")


def distribuicao_por_classe(base: pd.DataFrame) -> pd.DataFrame:
    tabelas = []
    for coluna in _categoricas(base):
        t = pd.crosstab(base[coluna], base[config.ALVO]).reindex(columns=[0, 1], fill_value=0)
        tabelas.append(pd.DataFrame({
            "variavel": coluna,
            "categoria": t.index,
            "nao_hospitalizados": t[0].to_numpy(),
            "hospitalizados": t[1].to_numpy(),
            "proporcao_hospitalizados": (t[1] / (t[0] + t[1])).to_numpy(),
        }))
    return pd.concat(tabelas, ignore_index=True)


def razoes_de_chances(distribuicao: pd.DataFrame) -> pd.DataFrame:
    """OR bruta de cada categoria contra a referência, com IC 95% (Wald).

    Soma 0,5 às células (correção de Haldane) quando alguma é zero.
    """
    linhas = []
    for variavel, grupo in distribuicao.groupby("variavel", sort=False):
        grupo = grupo.set_index("categoria")
        referencia = REFERENCIAS.get(variavel, "nao")
        if referencia not in grupo.index:
            referencia = (grupo["hospitalizados"] + grupo["nao_hospitalizados"]).idxmax()
        c, d = grupo.loc[referencia, ["hospitalizados", "nao_hospitalizados"]].astype(float)
        for categoria, linha in grupo.iterrows():
            if categoria == referencia:
                continue
            celulas = np.array(
                [linha["hospitalizados"], linha["nao_hospitalizados"], c, d], dtype=float
            )
            if (celulas == 0).any():
                celulas += 0.5
            a_, b_, c_, d_ = celulas
            log_or = np.log((a_ * d_) / (b_ * c_))
            erro = np.sqrt((1 / celulas).sum())
            linhas.append({
                "variavel": variavel, "categoria": categoria, "referencia": referencia,
                "razao_de_chances": np.exp(log_or),
                "ic95_inferior": np.exp(log_or - 1.96 * erro),
                "ic95_superior": np.exp(log_or + 1.96 * erro),
            })
    return pd.DataFrame(linhas)


def v_de_cramer(base: pd.DataFrame) -> pd.DataFrame:
    """Só registros com as duas variáveis informadas.

    Poucas linhas 'nao_informado' em comum bastam para levar o V a ~0,7.
    """
    linhas = []
    informado = base[list(config.CATEGORICAS)] != "nao_informado"
    for a, b in combinations(config.CATEGORICAS, 2):
        validos = base[informado[a] & informado[b]]
        tabela = pd.crosstab(validos[a], validos[b]).to_numpy()
        valor = association(tabela, method="cramer") if min(tabela.shape, default=0) > 1 else np.nan
        linhas.append({"variavel_1": a, "variavel_2": b, "v_de_cramer": valor})
    return pd.DataFrame(linhas).sort_values("v_de_cramer", ascending=False)


def _proporcao_por(base: pd.DataFrame, coluna: str) -> pd.DataFrame:
    t = base.groupby(coluna)[config.ALVO].agg(["size", "sum", "mean"])
    t.columns = ["notificacoes", "hospitalizacoes", "proporcao"]
    return t.reset_index()


def _salvar(figura, nome: str) -> None:
    figura.tight_layout()
    figura.savefig(config.DIR_FIGURAS / nome, dpi=200)
    plt.close(figura)


def gerar_figuras(base: pd.DataFrame, semanal: pd.DataFrame, por_uf: pd.DataFrame) -> None:
    figura, eixos = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    rotulos = semanal["semana_epi"].astype(str)
    for eixo, coluna, titulo in zip(
        eixos, ("notificacoes", "hospitalizacoes"), ("Notificações", "Hospitalizações")
    ):
        eixo.bar(rotulos, semanal[coluna])
        eixo.set_ylabel(titulo)
    eixos[1].set_xlabel("Semana epidemiológica dos primeiros sintomas")
    eixos[1].tick_params(axis="x", rotation=90, labelsize=7)
    _salvar(figura, "curva_semanal.png")

    figura, eixo = plt.subplots(figsize=(11, 4))
    ordenado = por_uf.sort_values("proporcao", ascending=False)
    eixo.bar(ordenado["uf"], ordenado["proporcao"] * 100)
    eixo.set_ylabel("Hospitalizados (%)")
    _salvar(figura, "hospitalizacao_por_uf.png")

    for coluna, nome in (
        ("idade_anos", "Idade (anos)"),
        ("dias_sintomas_notificacao", "Dias entre sintomas e notificação"),
    ):
        figura, eixo = plt.subplots(figsize=(8, 4))
        bins = np.arange(0, base[coluna].max() + 2)
        for classe, rotulo in ((0, "Não hospitalizado"), (1, "Hospitalizado")):
            eixo.hist(
                base.loc[base[config.ALVO] == classe, coluna], bins=bins,
                density=True, alpha=0.55, label=rotulo,
            )
        eixo.set_xlabel(nome)
        eixo.set_ylabel("Densidade")
        eixo.legend()
        _salvar(figura, f"distribuicao_{coluna}.png")


def analisar(base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Descrições usam a base toda; associações com o desfecho, só o treino."""
    treino = base[base["particao"] == "treino"]
    distribuicao = distribuicao_por_classe(treino)
    semanal = _proporcao_por(base, "semana_epi")
    por_uf = _proporcao_por(base, "uf")
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    gerar_figuras(treino, semanal, por_uf)
    return {
        "completude": completude(base),
        "distribuicao_por_classe_treino": distribuicao,
        "razoes_de_chances_treino": razoes_de_chances(distribuicao),
        "resumo_numericas_treino": (
            treino.groupby(config.ALVO)[list(config.NUMERICAS)].describe().T.reset_index()
        ),
        "v_de_cramer_treino": v_de_cramer(treino),
        "curva_semanal": semanal,
        "hospitalizacao_por_uf": por_uf,
    }

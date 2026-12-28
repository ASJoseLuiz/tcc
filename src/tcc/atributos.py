"""Codificação e criação de atributos (Quadro 2, Seção 3.2).

Só há transformações que não "aprendem" nada com os dados. Percentil 99,
categorias raras, padronização e one-hot ficam em preprocessamento.py.
"""

import pandas as pd

from tcc import config

NAO_INFORMADO = "nao_informado"
SIM_NAO = {"1": "sim", "2": "nao"}
SEXO = {"F": "feminino", "M": "masculino"}
GESTANTE = {
    "1": "gestante", "2": "gestante", "3": "gestante", "4": "gestante",
    "5": "nao_gestante", "6": "nao_se_aplica",
}
RACA = {"1": "branca", "2": "preta", "3": "amarela", "4": "parda", "5": "indigena"}
ESCOLARIDADE = {
    "0": "analfabeto", "1": "fund1_incompleto", "2": "fund1_completo",
    "3": "fund2_incompleto", "4": "fund_completo", "5": "medio_incompleto",
    "6": "medio_completo", "7": "superior_incompleto", "8": "superior_completo",
    "10": "nao_se_aplica",
}
SIGLA_PARA_REGIAO = {sigla: regiao for sigla, regiao in config.UFS.values()}


def _mapear(serie: pd.Series, mapa: dict[str, str]) -> pd.Series:
    return serie.map(mapa).fillna(NAO_INFORMADO).astype("str")


def _semana_epidemiologica(datas: pd.Series) -> pd.Series:
    """AAAASS no calendário do SINAN (domingo a sábado).

    A quarta-feira da semana define o ano e o número da semana.
    """
    dias_desde_domingo = (datas.dt.day_of_week + 1) % 7
    quarta = datas + pd.to_timedelta(3 - dias_desde_domingo, unit="D")
    return (quarta.dt.year * 100 + (quarta.dt.day_of_year - 1) // 7 + 1).astype("int64")


def construir_atributos(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Gera a base analítica e a contagem das inconsistências recodificadas."""
    base = pd.DataFrame(index=df.index)

    base["idade_anos"] = df["idade_anos"].astype("float64")
    base["faixa_etaria"] = pd.cut(
        base["idade_anos"], config.FAIXAS_IDADE,
        labels=config.ROTULOS_IDADE, right=False,
    ).astype("str")
    base["sexo"] = _mapear(df["CS_SEXO"].str.upper(), SEXO)

    # Coerência entre gestação, sexo e idade (Seção 3.5)
    base["gestante"] = _mapear(df["CS_GESTANT"], GESTANTE)
    minimo, maximo = config.IDADE_GESTACAO_PLAUSIVEL
    gestante = base["gestante"] == "gestante"
    homem = gestante & (base["sexo"] == "masculino")
    idade_incompativel = gestante & ~homem & ~base["idade_anos"].between(minimo, maximo)
    base.loc[homem | idade_incompativel, "gestante"] = NAO_INFORMADO
    inconsistencias = {
        "gestante_sexo_masculino": int(homem.sum()),
        "gestante_idade_incompativel": int(idade_incompativel.sum()),
    }

    base["raca_cor"] = _mapear(df["CS_RACA"], RACA)
    base["escolaridade"] = _mapear(df["CS_ESCOL_N"], ESCOLARIDADE)

    for original, nome in zip(
        (*config.SINAIS, *config.COMORBIDADES),
        (*config.F_SINAIS, *config.F_COMORBIDADES),
    ):
        base[nome] = _mapear(df[original], SIM_NAO)
    # Contam apenas respostas "sim"
    base["n_sinais"] = (base[list(config.F_SINAIS)] == "sim").sum(axis=1)
    base["n_comorbidades"] = (base[list(config.F_COMORBIDADES)] == "sim").sum(axis=1)

    # SG_UF vem como código IBGE; aceita também a sigla
    codigo_para_sigla = {codigo: sigla for codigo, (sigla, _) in config.UFS.items()}
    sigla = df["SG_UF"].map(codigo_para_sigla)
    sigla = sigla.fillna(df["SG_UF"].where(df["SG_UF"].isin(SIGLA_PARA_REGIAO)))
    base["uf"] = sigla.fillna(NAO_INFORMADO).astype("str")
    base["regiao"] = _mapear(base["uf"], SIGLA_PARA_REGIAO)

    base["dias_sintomas_notificacao"] = df["dias_sintomas_notificacao"].astype("int64")

    # Sinais de alarme: SOMENTE para medir o efeito do vazamento
    for coluna in sorted(c for c in df.columns if c.startswith(config.PREFIXO_ALARME)):
        nome = "alarme_" + coluna.removeprefix(config.PREFIXO_ALARME).lower()
        base[nome] = _mapear(df[coluna], SIM_NAO)

    # Metadados (nunca são preditores)
    base["id_mn_resi"] = df["ID_MN_RESI"].str.strip()
    base["dt_sin_pri"] = df["dt_sin_pri"]
    base["dt_notific"] = df["dt_notific"]
    sem = df["SEM_PRI"].str.strip()
    sem = pd.to_numeric(sem.where(sem.str.fullmatch(r"20\d{2}(0[1-9]|[1-4]\d|5[0-3])")))
    base["semana_epi"] = (
        sem.astype("float64").fillna(_semana_epidemiologica(df["dt_sin_pri"])).astype("int64")
    )

    base[config.ALVO] = (df["HOSPITALIZ"] == "1").astype("int8")
    return base.reset_index(drop=True), inconsistencias

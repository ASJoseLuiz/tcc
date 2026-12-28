"""Padronização dos campos e critérios de inclusão (Seção 3.4, Figura 1)."""

from datetime import date

import pandas as pd

from tcc import config

FORMATOS_DATA = ("%Y-%m-%d", "%d/%m/%Y", "%Y%m%d")


def normalizar_codigo(serie: pd.Series) -> pd.Series:
    """'01', '1.0' e ' 1 ' viram '1'; vazio continua vazio; '0' continua '0'."""
    s = serie.str.strip().str.replace(r"\.0$", "", regex=True)
    return s.str.replace(r"^0+(?=\d)", "", regex=True)


def converter_data(serie: pd.Series) -> pd.Series:
    """Aceita apenas os formatos conhecidos; o restante vira NaT."""
    s = serie.str.strip()
    datas = pd.to_datetime(s, format=FORMATOS_DATA[0], errors="coerce")
    for formato in FORMATOS_DATA[1:]:
        datas = datas.fillna(pd.to_datetime(s, format=formato, errors="coerce"))
    return datas


def converter_idade(serie: pd.Series) -> pd.Series:
    """NU_IDADE_N (UQQQ) para anos. Unidade inválida ou fora de 0-110 vira NaN."""
    s = serie.str.strip().str.replace(r"\.0$", "", regex=True)
    valido = s.str.fullmatch(r"[1-4]\d{3}")
    unidade = pd.to_numeric(s.where(valido).str[0], errors="coerce")
    quantidade = pd.to_numeric(s.where(valido).str[1:], errors="coerce")
    por_ano = unidade.map({1: 24 * 365.25, 2: 365.25, 3: 12.0, 4: 1.0})
    anos = (quantidade / por_ano).astype("float64")
    return anos.where(anos.between(0, config.IDADE_MAXIMA))


def padronizar(bruto: pd.DataFrame) -> pd.DataFrame:
    df = bruto.copy()
    codigos = [
        c for c in df.columns
        if c not in ("NU_IDADE_N", "DT_SIN_PRI", "DT_NOTIFIC", "SEM_PRI", "ID_MN_RESI")
    ]
    for coluna in codigos:
        df[coluna] = normalizar_codigo(df[coluna])
    df["dt_sin_pri"] = converter_data(df["DT_SIN_PRI"])
    df["dt_notific"] = converter_data(df["DT_NOTIFIC"])
    df["dias_sintomas_notificacao"] = (df["dt_notific"] - df["dt_sin_pri"]).dt.days
    df["idade_anos"] = converter_idade(df["NU_IDADE_N"])
    return df


def aplicar_criterios(
    df: pd.DataFrame, data_download: date, excluir_descartados: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aplica os filtros em sequência.

    Retorna (base filtrada, fluxo de seleção, registros antes do filtro de desfecho).
    """
    fluxo = [{"etapa": "registros brutos", "excluidos": 0, "restantes": len(df)}]

    def filtrar(dados: pd.DataFrame, manter: pd.Series, etapa: str) -> pd.DataFrame:
        resultado = dados[manter]
        fluxo.append({
            "etapa": etapa,
            "excluidos": len(dados) - len(resultado),
            "restantes": len(resultado),
        })
        return resultado

    limite = pd.Timestamp(data_download)
    df = filtrar(
        df,
        df["dias_sintomas_notificacao"].between(0, config.INTERVALO_MAXIMO_DIAS)
        & (df["dt_notific"] <= limite),
        "consistência temporal",
    )
    df = filtrar(df, df["idade_anos"].notna(), "validação da idade")
    if excluir_descartados:
        df = filtrar(
            df,
            ~df["CLASSI_FIN"].isin(config.CLASSIFICACOES_DESCARTADAS),
            "casos prováveis",
        )
    antes_desfecho = df
    df = filtrar(df, df["HOSPITALIZ"].isin(["1", "2"]), "desfecho informado")
    return df, pd.DataFrame(fluxo), antes_desfecho


def exclusoes_por_desfecho(antes_desfecho: pd.DataFrame) -> pd.DataFrame:
    """Proporção excluída por desfecho ignorado/em branco, por UF e faixa etária."""
    excluido = ~antes_desfecho["HOSPITALIZ"].isin(["1", "2"])
    grupos = {
        "uf": antes_desfecho["SG_UF"].map(lambda c: config.UFS.get(c, (c or "vazio",))[0]),
        "faixa_etaria": pd.cut(
            antes_desfecho["idade_anos"], config.FAIXAS_IDADE,
            labels=config.ROTULOS_IDADE, right=False,
        ),
    }
    tabelas = []
    for nome, grupo in grupos.items():
        tabela = excluido.groupby(grupo, observed=True).agg(["size", "sum", "mean"])
        tabela.columns = ["registros", "excluidos", "proporcao_excluida"]
        tabela.index.name = "grupo"
        tabelas.append(tabela.reset_index().assign(variavel=nome))
    return pd.concat(tabelas, ignore_index=True)

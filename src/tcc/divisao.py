from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tcc import config


def dividir_estratificado(y: pd.Series, semente: int = config.SEMENTE) -> pd.Series:
    _, teste = train_test_split(
        np.arange(len(y)), test_size=config.PROPORCAO_TESTE,
        stratify=y, random_state=semente,
    )
    particao = np.full(len(y), "treino", dtype=object)
    particao[teste] = "teste"
    return pd.Series(particao, index=y.index, dtype="str")


def dividir_temporal(base: pd.DataFrame, data_download: date) -> pd.Series:
    # Semanas com menos de 60 dias até o download ficam 'fora': casos ainda em aberto
    dias_desde_domingo = (base["dt_sin_pri"].dt.day_of_week + 1) % 7
    fim_da_semana = base["dt_sin_pri"] + pd.to_timedelta(6 - dias_desde_domingo, unit="D")
    limite = pd.Timestamp(data_download - timedelta(days=config.DIAS_MATURACAO))
    # Decide por semana inteira, para não dividir uma semana entre treino e teste
    fim_por_semana = fim_da_semana.groupby(base["semana_epi"]).agg(lambda s: s.mode().iloc[0])
    semanas_maduras = fim_por_semana[fim_por_semana <= limite].index
    elegivel = base["semana_epi"].isin(semanas_maduras)

    particao = pd.Series("fora", index=base.index, dtype="str")
    contagem = base.loc[elegivel, "semana_epi"].value_counts().sort_index()
    if len(contagem) < 2:
        return particao

    acumulado = contagem.cumsum() / contagem.sum()
    corte = (acumulado.iloc[:-1] - (1 - config.PROPORCAO_TESTE)).abs().idxmin()
    particao[elegivel & (base["semana_epi"] <= corte)] = "treino"
    particao[elegivel & (base["semana_epi"] > corte)] = "teste"
    return particao

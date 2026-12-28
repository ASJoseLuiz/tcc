"""Checagens de integridade: o processamento falha se alguma não passar."""

import pandas as pd

from tcc import config


def validar(base: pd.DataFrame) -> list[str]:
    preditores = list(config.PREDITORES)
    checagens = {
        "base não vazia": len(base) > 0,
        "desfecho binário com as duas classes": set(base[config.ALVO].unique()) == {0, 1},
        "preditores sem valores nulos": not base[preditores].isna().any().any(),
        "idade entre 0 e 110": base["idade_anos"].between(0, config.IDADE_MAXIMA).all(),
        "intervalo entre 0 e 30 dias": base["dias_sintomas_notificacao"]
        .between(0, config.INTERVALO_MAXIMO_DIAS).all(),
        "nenhum alarme ou metadado entre os preditores": not any(
            c.startswith("alarme_")
            or c in (config.ALVO, "id_mn_resi", "semana_epi", "particao", "particao_temporal")
            for c in preditores
        ),
        "partições apenas treino/teste": set(base["particao"].unique()) == {"treino", "teste"},
    }
    falhas = [nome for nome, ok in checagens.items() if not ok]
    if falhas:
        raise AssertionError(f"Validação falhou: {falhas}")
    return list(checagens)

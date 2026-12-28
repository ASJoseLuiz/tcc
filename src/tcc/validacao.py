"""Checagens de integridade: o processamento falha se alguma não passar."""

import pandas as pd

from tcc import config


def _divisao_estratificada_ok(base: pd.DataFrame) -> bool:
    teste = base["particao"] == "teste"
    taxas = base.groupby("particao")[config.ALVO].mean()
    return bool(
        abs(teste.mean() - config.PROPORCAO_TESTE) < 0.01 and taxas.max() - taxas.min() < 0.01
    )


def _divisao_temporal_ok(base: pd.DataFrame) -> bool:
    """Treino inteiro antes do teste, com as duas classes em ambos."""
    grupos = base.groupby("particao_temporal")
    if not {"treino", "teste"} <= set(grupos.groups):
        return False
    semanas, classes = grupos["semana_epi"], grupos[config.ALVO].nunique()
    return bool(
        semanas.max()["treino"] < semanas.min()["teste"]
        and classes["treino"] == classes["teste"] == 2
    )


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
        "teste com ~20% e mesma proporção de positivos": _divisao_estratificada_ok(base),
        "treino temporal anterior ao teste": _divisao_temporal_ok(base),
    }
    falhas = [nome for nome, ok in checagens.items() if not ok]
    if falhas:
        raise AssertionError(f"Validação falhou: {falhas}")
    return list(checagens)

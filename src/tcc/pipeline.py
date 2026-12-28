"""Orquestração do processamento: leitura -> limpeza -> atributos -> divisão -> validação."""

import json
import platform
from datetime import date
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from tcc import atributos, config, divisao, exploratoria, leitura, limpeza, validacao

BIBLIOTECAS = (
    "pandas", "numpy", "pyarrow", "scikit-learn", "imbalanced-learn",
    "xgboost", "lightgbm", "shap",
)


def _montar_base(dados, data_download, excluir_descartados=True):
    filtrados, fluxo, antes_desfecho = limpeza.aplicar_criterios(
        dados, data_download, excluir_descartados
    )
    base, inconsistencias = atributos.construir_atributos(filtrados)
    base["particao"] = divisao.dividir_estratificado(base[config.ALVO])
    base["particao_temporal"] = divisao.dividir_temporal(base, data_download)
    return base, fluxo, antes_desfecho, inconsistencias


def _alertas(fluxo: pd.DataFrame) -> list[str]:
    """Situações que não invalidam a base, mas afetam a metodologia."""
    alertas = []
    excluidos = fluxo.set_index("etapa")["excluidos"]
    if excluidos["casos prováveis"] == 0:
        alertas.append(
            "nenhum registro descartado (CLASSI_FIN 5) no arquivo: a base com todas "
            "as notificações é idêntica à principal"
        )
    return alertas


def _dicionario(base: pd.DataFrame) -> pd.DataFrame:
    def papel(coluna: str) -> str:
        if coluna == config.ALVO:
            return "desfecho"
        if coluna in config.PREDITORES:
            return "preditor"
        if coluna.startswith("alarme_"):
            return "somente análise de vazamento"
        return "metadado"

    return pd.DataFrame([
        {
            "variavel": c, "papel": papel(c), "tipo": str(base[c].dtype),
            "valores": " | ".join(sorted(map(str, base[c].unique())))
            if base[c].nunique() <= 30 else f"{base[c].nunique()} valores distintos",
        }
        for c in base.columns
    ])


def processar(
    arquivo: Path, data_download: date | None, sem_exploratoria: bool = False
) -> None:
    """Bruto -> base analítica validada, tabelas e manifesto."""
    config.DIR_PROCESSADO.mkdir(parents=True, exist_ok=True)
    config.DIR_TABELAS.mkdir(parents=True, exist_ok=True)

    manifesto = leitura.congelar_versao(arquivo, config.MANIFESTO, data_download)
    data_download = date.fromisoformat(manifesto["data_download"])

    print("Lendo o arquivo bruto...")
    bruto = leitura.ler_bruto(arquivo)
    dados = limpeza.padronizar(bruto)

    print("Aplicando critérios e criando atributos...")
    base, fluxo, antes_desfecho, inconsistencias = _montar_base(dados, data_download)
    validacoes = validacao.validar(base)
    todas, fluxo_todas, _, _ = _montar_base(dados, data_download, excluir_descartados=False)
    validacao.validar(todas)
    alertas = _alertas(fluxo)

    base.to_parquet(config.BASE_ANALITICA, index=False)
    todas.to_parquet(config.BASE_TODAS, index=False)

    tabelas = {
        "fluxo_selecao": fluxo,
        "fluxo_selecao_todas_notificacoes": fluxo_todas,
        "exclusoes_desfecho_ignorado": limpeza.exclusoes_por_desfecho(antes_desfecho),
        "classificacao_final_bruta": dados["CLASSI_FIN"].replace("", "em branco")
        .value_counts().rename_axis("CLASSI_FIN").reset_index(name="registros"),
        "dicionario_variaveis": _dicionario(base),
    }
    if not sem_exploratoria:
        print("Análise exploratória...")
        tabelas |= exploratoria.analisar(base)
    for nome, tabela in tabelas.items():
        tabela.to_csv(config.DIR_TABELAS / f"{nome}.csv", index=False, encoding="utf-8-sig")

    contagens = {
        esquema: base.groupby(esquema)[config.ALVO].agg(["size", "sum"]).to_dict("index")
        for esquema in ("particao", "particao_temporal")
    }
    manifesto |= {
        "registros_brutos": len(bruto),
        "registros_base_analitica": len(base),
        "hospitalizados": int(base[config.ALVO].sum()),
        "particoes": {
            e: {k: {"n": int(v["size"]), "positivos": int(v["sum"])} for k, v in d.items()}
            for e, d in contagens.items()
        },
        "inconsistencias_recodificadas": inconsistencias,
        "validacoes_aprovadas": validacoes,
        "alertas": alertas,
        "semente": config.SEMENTE,
        "python": platform.python_version(),
        "bibliotecas": {nome: version(nome) for nome in BIBLIOTECAS},
    }
    config.MANIFESTO.write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(fluxo.to_string(index=False))
    print(f"Hospitalizados: {base[config.ALVO].sum()} ({base[config.ALVO].mean():.2%})")
    for alerta in alertas:
        print(f"ALERTA: {alerta}")

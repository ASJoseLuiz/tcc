"""Processamento da base de dengue do SINAN. Uso: uv run tcc --help"""

import argparse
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


def processar(arquivo: Path, data_download: date | None, sem_exploratoria: bool = False):
    config.DIR_PROCESSADO.mkdir(parents=True, exist_ok=True)
    config.DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    caminho_manifesto = config.DIR_PROCESSADO / "manifesto.json"

    manifesto = leitura.congelar_versao(arquivo, caminho_manifesto, data_download)
    data_download = date.fromisoformat(manifesto["data_download"])

    print("Lendo o arquivo bruto...")
    bruto = leitura.ler_bruto(arquivo)
    dados = limpeza.padronizar(bruto)

    print("Aplicando critérios e criando atributos...")
    base, fluxo, antes_desfecho, inconsistencias = _montar_base(dados, data_download)
    validacoes = validacao.validar(base)
    todas, fluxo_todas, _, _ = _montar_base(dados, data_download, excluir_descartados=False)

    base.to_parquet(config.DIR_PROCESSADO / "base_analitica.parquet", index=False)
    todas.to_parquet(config.DIR_PROCESSADO / "base_todas_notificacoes.parquet", index=False)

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
        "semente": config.SEMENTE,
        "python": platform.python_version(),
        "bibliotecas": {nome: version(nome) for nome in BIBLIOTECAS},
    }
    caminho_manifesto.write_text(
        json.dumps(manifesto, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(fluxo.to_string(index=False))
    print(f"Hospitalizados: {base[config.ALVO].sum()} ({base[config.ALVO].mean():.2%})")


def main() -> None:
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("--arquivo", type=Path, default=config.ARQUIVO_BRUTO)
    analisador.add_argument(
        "--data-download", type=date.fromisoformat,
        help="AAAA-MM-DD; obrigatória na primeira execução",
    )
    analisador.add_argument("--sem-exploratoria", action="store_true")
    args = analisador.parse_args()
    processar(args.arquivo, args.data_download, args.sem_exploratoria)

"""Processamento da base de dengue do SINAN. Uso: uv run tcc --help"""

import argparse
from datetime import date
from pathlib import Path

import matplotlib

from tcc import config
from tcc.pipeline import processar


def main() -> None:
    matplotlib.use("Agg")  # só grava as figuras, sem abrir janela
    analisador = argparse.ArgumentParser(description=__doc__)
    analisador.add_argument("--arquivo", type=Path, default=config.ARQUIVO_BRUTO)
    analisador.add_argument(
        "--data-download", type=date.fromisoformat,
        help="AAAA-MM-DD; obrigatória na primeira execução",
    )
    analisador.add_argument("--sem-exploratoria", action="store_true")
    args = analisador.parse_args()
    processar(args.arquivo, args.data_download, args.sem_exploratoria)

import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

from tcc import config


def calcular_sha256(caminho: Path) -> str:
    with caminho.open("rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def _limpar_nome(nome: str) -> str:
    return nome.replace("ï»¿", "").strip().strip('"').upper()


def ler_bruto(caminho: Path) -> pd.DataFrame:
    with caminho.open(encoding="latin-1") as arquivo:
        cabecalho = arquivo.readline()
    separador = ";" if cabecalho.count(";") > cabecalho.count(",") else ","

    def usar(nome: str) -> bool:
        nome = _limpar_nome(nome)
        return nome in config.COLUNAS_OBRIGATORIAS or nome.startswith(config.PREFIXO_ALARME)

    # Tudo como texto, para preservar zeros à esquerda
    df = pd.read_csv(
        caminho, sep=separador, dtype=str, keep_default_na=False,
        encoding="latin-1", usecols=usar,
    )
    df.columns = [_limpar_nome(c) for c in df.columns]

    ausentes = sorted(set(config.COLUNAS_OBRIGATORIAS) - set(df.columns))
    if ausentes:
        raise ValueError(f"Colunas ausentes no arquivo: {ausentes}")
    return df


def congelar_versao(caminho: Path, destino: Path, data_download: date | None) -> dict:
    sha256 = calcular_sha256(caminho)
    if destino.exists():
        manifesto = json.loads(destino.read_text(encoding="utf-8"))
        if manifesto["sha256"] != sha256:
            raise ValueError(
                f"O arquivo mudou em relação à versão congelada em {destino}. "
                "Restaure o original ou apague o manifesto para congelar a nova versão."
            )
        if data_download and data_download.isoformat() != manifesto["data_download"]:
            raise ValueError(
                f"Data de download difere da registrada ({manifesto['data_download']})."
            )
        return manifesto

    if data_download is None:
        raise ValueError("Na primeira execução informe --data-download AAAA-MM-DD.")
    return {
        "arquivo": caminho.name,
        "sha256": sha256,
        "tamanho_bytes": caminho.stat().st_size,
        "data_download": data_download.isoformat(),
    }

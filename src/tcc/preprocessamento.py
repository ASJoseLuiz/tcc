from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from tcc import config
from tcc.divisao import dividir_estratificado

CONJUNTOS = ("principal", "com_alarme", "sem_leucopenia", "sem_contagens")
BALANCEAMENTOS = ("nenhum", "pesos", "subamostragem", "smotenc")


def colunas_do_conjunto(base: pd.DataFrame, conjunto: str = "principal") -> list[str]:
    colunas = list(config.PREDITORES)
    if conjunto == "com_alarme":
        colunas += [c for c in base.columns if c.startswith("alarme_")]
    elif conjunto == "sem_leucopenia":
        colunas.remove("leucopenia")
    elif conjunto == "sem_contagens":
        colunas = [c for c in colunas if c not in ("n_sinais", "n_comorbidades")]
    elif conjunto != "principal":
        raise ValueError(f"Conjunto desconhecido: {conjunto}. Use um de {CONJUNTOS}.")
    return colunas


def carregar_dados(
    particao: str,
    conjunto: str = "principal",
    esquema: str = "particao",
    arquivo: Path = config.BASE_ANALITICA,
    semente: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    base = pd.read_parquet(arquivo)
    if semente is not None:
        if esquema != "particao":
            raise ValueError("semente só se aplica à divisão estratificada.")
        base["particao"] = dividir_estratificado(base[config.ALVO], semente)
    base = base[base[esquema] == particao]
    X = base[colunas_do_conjunto(base, conjunto)].copy()
    if conjunto == "sem_leucopenia":
        # A contagem também não pode incluir a leucopenia
        X["n_sinais"] = X["n_sinais"] - (base["leucopenia"] == "sim")
    return X, base[config.ALVO]


class PreparadorTreino(TransformerMixin, BaseEstimator):
    # O percentil 99 e as categorias raras são aprendidos só no treino
    def __init__(
        self,
        percentil=config.PERCENTIL_INTERVALO,
        frequencia_minima=config.FREQUENCIA_MINIMA_CATEGORIA,
        protegidas=config.PROTEGIDAS_DE_AGRUPAMENTO,
    ):
        self.percentil = percentil
        self.frequencia_minima = frequencia_minima
        self.protegidas = protegidas

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.limite_intervalo_ = float(X["dias_sintomas_notificacao"].quantile(self.percentil))
        self.raras_ = {}
        for coluna in X.columns:
            if (
                coluna in config.NUMERICAS
                or coluna in self.protegidas
                or coluna.startswith("alarme_")
            ):
                continue
            frequencia = X[coluna].value_counts(normalize=True)
            raras = frequencia[frequencia < self.frequencia_minima].index.tolist()
            if raras:
                self.raras_[coluna] = raras
        return self

    def transform(self, X):
        X = X.copy()
        X["dias_sintomas_notificacao"] = (
            X["dias_sintomas_notificacao"].clip(upper=self.limite_intervalo_).astype("float64")
        )
        for coluna, raras in self.raras_.items():
            X[coluna] = X[coluna].mask(X[coluna].isin(raras), "outros")
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def montar_pipeline(
    modelo,
    conjunto_colunas: list[str] | None = None,
    balanceamento: str = "nenhum",
    padronizar: bool = False,
    semente: int = config.SEMENTE,
) -> Pipeline:
    if balanceamento not in BALANCEAMENTOS:
        raise ValueError(f"Use um de {BALANCEAMENTOS}.")
    colunas = list(conjunto_colunas or config.PREDITORES)
    numericas = [c for c in colunas if c in config.NUMERICAS]
    categoricas = [c for c in colunas if c not in config.NUMERICAS]
    opcoes = {"remainder": "passthrough", "verbose_feature_names_out": False}

    passos = [("preparar", PreparadorTreino())]
    # O SMOTE-NC mede distâncias: precisa de escala mesmo nos modelos de árvore
    if padronizar or balanceamento == "smotenc":
        escala = ColumnTransformer([("num", StandardScaler(), numericas)], **opcoes)
        passos.append(("escala", escala.set_output(transform="pandas")))

    # O imblearn só reamostra no fit, nunca na validação ou no teste
    if balanceamento == "subamostragem":
        passos.append(("balancear", RandomUnderSampler(random_state=semente)))
    elif balanceamento == "smotenc":
        passos.append(
            ("balancear", SMOTENC(categorical_features=categoricas, random_state=semente))
        )

    codificador = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    onehot = ColumnTransformer([("cat", codificador, categoricas)], **opcoes)
    passos += [("onehot", onehot.set_output(transform="pandas")), ("modelo", modelo)]
    return Pipeline(passos)


def parametros_de_pesos(y: pd.Series) -> dict:
    # Usar com balanceamento="pesos": pipe.fit(X, y, **parametros_de_pesos(y))
    return {"modelo__sample_weight": compute_sample_weight("balanced", y)}

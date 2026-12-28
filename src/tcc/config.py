from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
ARQUIVO_BRUTO = RAIZ / "data/raw/DENGBR26.csv"
DIR_PROCESSADO = RAIZ / "data/processed"
BASE_ANALITICA = DIR_PROCESSADO / "base_analitica.parquet"
BASE_TODAS = DIR_PROCESSADO / "base_todas_notificacoes.parquet"
MANIFESTO = RAIZ / "data/manifesto.json"
DIR_TABELAS = RAIZ / "reports/tabelas"
DIR_FIGURAS = RAIZ / "reports/figuras"

SEMENTE = 42
PROPORCAO_TESTE = 0.20

INTERVALO_MAXIMO_DIAS = 30
IDADE_MAXIMA = 110
CLASSIFICACOES_DESCARTADAS = ("5",)  # código 5 de CLASSI_FIN

PERCENTIL_INTERVALO = 0.99
FREQUENCIA_MINIMA_CATEGORIA = 0.01
IDADE_GESTACAO_PLAUSIVEL = (10, 55)
DIAS_MATURACAO = 60  # prazo de encerramento dos casos

# O limite superior de cada faixa não é incluído
FAIXAS_IDADE = (0, 2, 5, 15, 30, 45, 65, IDADE_MAXIMA + 1)
ROTULOS_IDADE = ("0-1", "2-4", "5-14", "15-29", "30-44", "45-64", "65+")

SINAIS = (
    "FEBRE", "MIALGIA", "CEFALEIA", "EXANTEMA", "VOMITO", "NAUSEA", "DOR_COSTAS",
    "CONJUNTVIT", "ARTRITE", "ARTRALGIA", "PETEQUIA_N", "LEUCOPENIA", "LACO",
    "DOR_RETRO",
)
COMORBIDADES = (
    "DIABETES", "HEMATOLOG", "HEPATOPAT", "RENAL", "HIPERTENSA", "ACIDO_PEPT",
    "AUTO_IMUNE",
)
DEMOGRAFICAS = ("NU_IDADE_N", "CS_SEXO", "CS_GESTANT", "CS_RACA", "CS_ESCOL_N")
GEOGRAFICAS = ("SG_UF", "ID_MN_RESI")
TEMPORAIS = ("DT_SIN_PRI", "DT_NOTIFIC", "SEM_PRI")

COLUNAS_OBRIGATORIAS = (
    *DEMOGRAFICAS, *SINAIS, *COMORBIDADES, *GEOGRAFICAS, *TEMPORAIS,
    "HOSPITALIZ", "CLASSI_FIN",
)
PREFIXO_ALARME = "ALRM_"

F_SINAIS = tuple(c.lower() for c in SINAIS)
F_COMORBIDADES = tuple(c.lower() for c in COMORBIDADES)

NUMERICAS = ("idade_anos", "dias_sintomas_notificacao", "n_sinais", "n_comorbidades")
CATEGORICAS = (
    "sexo", "gestante", "raca_cor", "escolaridade",
    *F_SINAIS, *F_COMORBIDADES, "uf", "regiao",
)
PREDITORES = (*NUMERICAS, *CATEGORICAS)
ALVO = "hospitalizado"

# Categorias raras mantidas por interesse clínico
PROTEGIDAS_DE_AGRUPAMENTO = ("gestante", *F_SINAIS, *F_COMORBIDADES)

# Código IBGE -> (sigla, região)
UFS = {
    "11": ("RO", "Norte"), "12": ("AC", "Norte"), "13": ("AM", "Norte"),
    "14": ("RR", "Norte"), "15": ("PA", "Norte"), "16": ("AP", "Norte"),
    "17": ("TO", "Norte"), "21": ("MA", "Nordeste"), "22": ("PI", "Nordeste"),
    "23": ("CE", "Nordeste"), "24": ("RN", "Nordeste"), "25": ("PB", "Nordeste"),
    "26": ("PE", "Nordeste"), "27": ("AL", "Nordeste"), "28": ("SE", "Nordeste"),
    "29": ("BA", "Nordeste"), "31": ("MG", "Sudeste"), "32": ("ES", "Sudeste"),
    "33": ("RJ", "Sudeste"), "35": ("SP", "Sudeste"), "41": ("PR", "Sul"),
    "42": ("SC", "Sul"), "43": ("RS", "Sul"), "50": ("MS", "Centro-Oeste"),
    "51": ("MT", "Centro-Oeste"), "52": ("GO", "Centro-Oeste"),
    "53": ("DF", "Centro-Oeste"),
}

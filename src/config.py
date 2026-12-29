"""
Configuração central de caminhos e parâmetros do projeto.

Todos os caminhos são relativos à raiz do repositório, com exceção de RAW_DIR,
que aponta para os CSVs da CVM. Esses arquivos não são versionados (2,1 GB) e
podem ser rebaixados de dados.cvm.gov.br — ver README.
"""

import os
import sys
from pathlib import Path

# O console do Windows abre em cp1252 e quebra ao imprimir acentuação. Força UTF-8
# para que os relatórios do pipeline saiam legíveis em qualquer terminal.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# --- Caminhos -----------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

# Diretório com as pastas dfp_cia_aberta_<ANO>/. Sobrescreva com a variável de
# ambiente CVM_RAW_DIR para apontar para outro local sem editar este arquivo.
RAW_DIR = Path(
    os.environ.get(
        "CVM_RAW_DIR",
        ROOT / "data" / "raw",
    )
)

DATA_DIR    = ROOT / "data"
STAGING_DIR = DATA_DIR / "staging"
MART_DIR    = DATA_DIR / "mart"
FIG_DIR     = ROOT / "reports" / "figuras"

for _d in (STAGING_DIR, MART_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Parâmetros do domínio ----------------------------------------------------

# O arquivo de 2025 entra só pelo PENÚLTIMO: recupera o exercício de 2024 das companhias
# que não têm entrega própria naquele ano.
ANOS = range(2010, 2026)
ULTIMO_EXERCICIO = 2024

# Demonstrações consolidadas necessárias e a conta extraída de cada uma.
# BPA  → Ativo Total                      (CD_CONTA == "1")
# BPP  → Patrimônio Líquido Consolidado   (por DS_CONTA; CD_CONTA varia por ano)
# DRE  → Lucro Líquido Consolidado        (por DS_CONTA; 3.09, 3.11 ou 3.13)
# A linha 4.01 da DRA traz o mesmo lucro, mas muitas companhias a entregaram zerada,
# sobretudo de 2009 a 2011. Por isso o lucro vem da DRE.
DEMONSTRACOES = ("BPA", "BPP", "DRE")

# --- Parâmetros de modelagem --------------------------------------------------

WINSOR = (0.01, 0.99)      # limites de winsorização, sempre estimados no treino
ANO_CORTE = 2017           # último ano do treino no split temporal estrito
DEFASAGEM = 1              # anos de defasagem das covariáveis (t-1 prevê t)
JANELA = 3                 # anos da janela deslizante das covariáveis
MIN_HIST = 2               # exercícios anteriores mínimos para a empresa entrar no risco
PENALIZER = 0.1            # penalização L2 (Ridge) do Cox
N_BOOT = 500               # reamostras do bootstrap
N_BOOT_PAREADO = 2000      # reamostras da diferença de AUC entre modelos
SEED = 42

# Critérios dos estágios (espelham o framework IFRS 9)
STAGE3_PL_RATIO_MAX = -0.10   # PL/Ativo abaixo deste valor
STAGE2_PL_RATIO_MAX = 0.05    # PL/Ativo baixo persistente

# Materialidade. Holdings pré-operacionais e veículos societários aparecem na DFP
# com balanço nominal — JBS N.V. reportou Ativo Total de R$ 67 no exercício de
# 2022, antes da reorganização. Índices calculados sobre bases dessa magnitude
# produzem valores extremos sem significado econômico, e a empresa não é sujeito
# de risco de crédito. O piso é conservador: a empresa mediana do painel tem
# R$ 2,5 bilhões em ativo, e o corte atinge 2,5% das linhas.
ATIVO_MINIMO = 1_000_000      # R$, em unidades

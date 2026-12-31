"""
Fonte alternativa do painel contábil: a tabela gold.painel_risco do Lakehouse CVM.

    python src/ingestao.py --fonte lakehouse

O padrão do projeto continua sendo os CSVs públicos da CVM, para que qualquer pessoa
reproduza os resultados sem conta no Azure. As regras são as mesmas nas duas fontes:
valor publicado na época, lucro da DRE e descarte de valor contraditório.

Use painel_risco, e não indicadores_credito: a segunda guarda o valor mais recente, já
com as reapresentações, e levaria para o passado uma informação que ninguém tinha.

Requer `pip install -r requirements-lakehouse.txt`, um login feito com
`databricks auth login` e SELECT na tabela. Nenhuma credencial fica no código.
"""

import os

import pandas as pd

TABELA = os.environ.get("CVM_TABELA_RISCO", "cvm_prod.gold.painel_risco")

COLUNAS = {
    "cnpj": "CNPJ_CIA", "denominacao": "DENOM_CIA", "ano": "EXERCICIO",
    "ativo_total": "ATIVO_TOTAL", "passivo_total": "PASSIVO_TOTAL",
    "patrimonio_liquido": "PATRIMONIO_LIQ", "lucro_liquido": "LUCRO_LIQ",
}
VALORES = ["ATIVO_TOTAL", "PASSIVO_TOTAL", "PATRIMONIO_LIQ", "LUCRO_LIQ"]


def formata_painel(bruto: pd.DataFrame, ultimo_exercicio: int | None = None) -> pd.DataFrame:
    """Converte a tabela do lakehouse para o formato de painel_contabil.parquet."""
    painel = bruto[list(COLUNAS)].rename(columns=COLUNAS)
    painel[VALORES] = painel[VALORES].astype(float)
    # Mesma regra da ingestão por CSV: exercício sem alguma das contas sai do painel.
    painel = painel.dropna(subset=VALORES)
    if ultimo_exercicio is not None:
        painel = painel[painel["EXERCICIO"] <= ultimo_exercicio]
    # A tabela guarda o nome de cada época; aqui vale o mais recente, como na outra fonte.
    nomes = painel.sort_values("EXERCICIO").groupby("CNPJ_CIA")["DENOM_CIA"].last()
    painel["DENOM_CIA"] = painel["CNPJ_CIA"].map(nomes)
    if painel.duplicated(["CNPJ_CIA", "EXERCICIO"]).any():
        raise ValueError(f"{TABELA} tem mais de uma linha por empresa e exercício")
    painel["EXERCICIO"] = painel["EXERCICIO"].astype("int64")
    return painel.sort_values(["CNPJ_CIA", "EXERCICIO"]).reset_index(drop=True)


def le_tabela() -> pd.DataFrame:
    from databricks.connect import DatabricksSession

    spark = DatabricksSession.builder.serverless(True).getOrCreate()
    try:
        bruto = spark.table(TABELA).select(*COLUNAS).toPandas()
        bruto.attrs = {}   # métricas do Spark que o pandas não consegue gravar em parquet
        return bruto
    finally:
        spark.stop()


def carrega_painel(ultimo_exercicio: int | None = None) -> pd.DataFrame:
    painel = formata_painel(le_tabela(), ultimo_exercicio)
    print(f"{TABELA}: {len(painel):,} linhas, {painel.CNPJ_CIA.nunique()} empresas, "
          f"exercícios {painel.EXERCICIO.min()}–{painel.EXERCICIO.max()}")
    return painel

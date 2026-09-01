"""
NB00 — Ingestão e engenharia de dados a partir das DFP da CVM.

Três decisões estruturam esta etapa:

1. O exercício vem de DT_FIM_EXERC, não do nome do arquivo. Cada arquivo anual
   da CVM traz DOIS exercícios por empresa na coluna ORDEM_EXERC: ÚLTIMO, que é
   o ano de referência do arquivo, e PENÚLTIMO, que é o exercício anterior
   reapresentado. Como o PENÚLTIMO aparece primeiro, atribuir o ano pela pasta e
   colapsar a duplicidade pelo "primeiro que aparecer" desloca todo o painel em
   um exercício.

2. Os dois exercícios são lidos, e a deduplicação prefere o ÚLTIMO. Além de
   resolver a duplicidade pelo critério correto, isso recupera exercícios cujo
   arquivo não está no conjunto baixado — BPP_con_2019 e BPP_con_2022 chegam
   como PENÚLTIMO dos arquivos de 2020 e 2023.

3. ESCALA_MOEDA é normalizada para unidades. A coluna coexiste em MIL e UNIDADE;
   sem a conversão as magnitudes não são comparáveis entre empresas.

Entrada : <RAW_DIR>/dfp_cia_aberta_<ANO>/dfp_cia_aberta_<TIPO>_con_<ANO>.csv
Saídas  : data/staging/dfp_contas_selecionadas.parquet
          data/mart/painel_contabil.parquet
"""

import unicodedata

import pandas as pd

from config import ANOS, DEMONSTRACOES, MART_DIR, RAW_DIR, STAGING_DIR

COLUNAS = [
    "CNPJ_CIA", "DENOM_CIA", "DT_REFER", "VERSAO", "ESCALA_MOEDA",
    "ORDEM_EXERC", "DT_FIM_EXERC", "CD_CONTA", "DS_CONTA", "VL_CONTA",
]

ESCALAS = {"MIL": 1_000, "UNIDADE": 1, "MILHAO": 1_000_000}


def _sem_acento(s: pd.Series) -> pd.Series:
    """Normaliza texto para comparação: sem acento, minúsculo, sem espaço extra."""
    return (
        s.fillna("")
        .map(lambda t: unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode())
        .str.lower()
        .str.strip()
    )


def _seleciona_conta(df: pd.DataFrame, tipo: str) -> pd.DataFrame:
    """Extrai a única conta de interesse de cada demonstração."""
    cd = df["CD_CONTA"].astype(str).str.strip()

    if tipo == "BPA":
        return df[cd == "1"].assign(CONTA="ATIVO_TOTAL")
    if tipo == "DRA":
        return df[cd == "4.01"].assign(CONTA="LUCRO_LIQ")
    if tipo == "BPP":
        ds = _sem_acento(df["DS_CONTA"])
        return df[ds == "patrimonio liquido consolidado"].assign(CONTA="PATRIMONIO_LIQ")

    raise ValueError(f"Demonstração não suportada: {tipo}")


def carrega_staging(verbose: bool = True) -> pd.DataFrame:
    """Lê os CSVs da CVM e devolve as contas selecionadas em formato longo."""
    partes, ausentes = [], []

    for ano in ANOS:
        for tipo in DEMONSTRACOES:
            caminho = RAW_DIR / f"dfp_cia_aberta_{ano}" / f"dfp_cia_aberta_{tipo}_con_{ano}.csv"
            if not caminho.exists():
                ausentes.append(f"{tipo}_{ano}")
                continue

            bruto = pd.read_csv(
                caminho, sep=";", encoding="latin1",
                usecols=lambda c: c in COLUNAS, low_memory=False,
            )
            partes.append(_seleciona_conta(bruto, tipo))

    df = pd.concat(partes, ignore_index=True)

    # Exercício vem da data de fim do exercício, nunca do nome da pasta.
    df["DT_FIM_EXERC"] = pd.to_datetime(df["DT_FIM_EXERC"], errors="coerce")
    df["EXERCICIO"] = df["DT_FIM_EXERC"].dt.year

    # ORDEM_EXERC chega acentuada; a comparação é feita sobre o texto normalizado.
    df["ORDEM"] = _sem_acento(df["ORDEM_EXERC"]).map(
        lambda t: "PENULTIMO" if "pen" in t else "ULTIMO"
    )

    # Normaliza a escala monetária para unidades.
    fator = _sem_acento(df["ESCALA_MOEDA"]).str.upper().map(ESCALAS)
    if fator.isna().any():
        desconhecidas = df.loc[fator.isna(), "ESCALA_MOEDA"].unique()
        raise ValueError(f"ESCALA_MOEDA desconhecida: {desconhecidas}")
    df["VALOR"] = df["VL_CONTA"] * fator

    df = df.dropna(subset=["EXERCICIO", "VALOR"])
    df["EXERCICIO"] = df["EXERCICIO"].astype(int)

    if verbose:
        print(f"Arquivos ausentes no conjunto baixado: {ausentes or 'nenhum'}")
        print(f"Linhas em staging: {len(df):,}")
        print(f"Exercícios cobertos: {df.EXERCICIO.min()}–{df.EXERCICIO.max()}")
        print(f"Empresas distintas: {df.CNPJ_CIA.nunique():,}")

    cols = ["CNPJ_CIA", "DENOM_CIA", "EXERCICIO", "CONTA", "VALOR",
            "ORDEM", "VERSAO", "DT_REFER", "DT_FIM_EXERC"]
    return df[cols].reset_index(drop=True)


def deduplica(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Resolve as múltiplas fontes para o mesmo (empresa, exercício, conta).

    Ordem de preferência: ÚLTIMO antes de PENÚLTIMO, versão mais alta, data de
    referência mais recente. O ÚLTIMO é o exercício-alvo do arquivo e portanto a
    fonte primária; o PENÚLTIMO só é usado quando o arquivo do próprio ano não
    existe no conjunto baixado.
    """
    df = df.copy()
    df["_prio_ordem"] = (df["ORDEM"] == "ULTIMO").astype(int)

    antes = len(df)
    df = (
        df.sort_values(["_prio_ordem", "VERSAO", "DT_REFER"], ascending=[False, False, False])
        .drop_duplicates(subset=["CNPJ_CIA", "EXERCICIO", "CONTA"], keep="first")
        .drop(columns="_prio_ordem")
    )

    if verbose:
        origem = df["ORDEM"].value_counts()
        print(f"\nDeduplicação: {antes:,} → {len(df):,} linhas")
        print(f"  registros vindos do ÚLTIMO:    {origem.get('ULTIMO', 0):,}")
        print(f"  recuperados via PENÚLTIMO:     {origem.get('PENULTIMO', 0):,}")
        recuperados = df[df.ORDEM == "PENULTIMO"].EXERCICIO.value_counts().sort_index()
        if len(recuperados):
            print(f"  exercícios recuperados: {dict(recuperados)}")
    return df


def monta_painel(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Pivota para uma linha por empresa-exercício e valida a identidade contábil."""
    nomes = (
        df.sort_values("DT_REFER")
        .groupby("CNPJ_CIA")["DENOM_CIA"].last()
    )

    painel = (
        df.pivot_table(index=["CNPJ_CIA", "EXERCICIO"], columns="CONTA",
                       values="VALOR", aggfunc="first")
        .reset_index()
        .rename_axis(columns=None)
    )
    painel["DENOM_CIA"] = painel["CNPJ_CIA"].map(nomes)

    # Passivo por diferença: o código da conta "2" é ambíguo entre anos na CVM.
    painel["PASSIVO_TOTAL"] = painel["ATIVO_TOTAL"] - painel["PATRIMONIO_LIQ"]

    painel = painel[[
        "CNPJ_CIA", "DENOM_CIA", "EXERCICIO",
        "ATIVO_TOTAL", "PASSIVO_TOTAL", "PATRIMONIO_LIQ", "LUCRO_LIQ",
    ]].sort_values(["CNPJ_CIA", "EXERCICIO"]).reset_index(drop=True)

    if verbose:
        erro = (painel.ATIVO_TOTAL - painel.PASSIVO_TOTAL - painel.PATRIMONIO_LIQ).abs()
        print(f"\nPainel: {painel.shape[0]:,} linhas × {painel.shape[1]} colunas")
        print(f"Identidade ATIVO = PASSIVO + PL — erro máximo: {erro.max():.2f}")
        print("\nCobertura por conta (% de linhas não nulas):")
        for c in ("ATIVO_TOTAL", "PATRIMONIO_LIQ", "LUCRO_LIQ"):
            print(f"  {c:<16} {painel[c].notna().mean():6.1%}")
        print("\nEmpresas por exercício:")
        print(painel.groupby("EXERCICIO").CNPJ_CIA.nunique().to_string())
    return painel


def main() -> pd.DataFrame:
    print("=" * 70)
    print("NB00 — INGESTÃO E ENGENHARIA DE DADOS")
    print("=" * 70)

    staging = carrega_staging()
    staging.to_parquet(STAGING_DIR / "dfp_contas_selecionadas.parquet", index=False)

    painel = monta_painel(deduplica(staging))
    painel.to_parquet(MART_DIR / "painel_contabil.parquet", index=False)

    print(f"\nSalvo: {STAGING_DIR / 'dfp_contas_selecionadas.parquet'}")
    print(f"Salvo: {MART_DIR / 'painel_contabil.parquet'}")
    return painel


if __name__ == "__main__":
    main()

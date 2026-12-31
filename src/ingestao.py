"""
NB00 — Ingestão e engenharia de dados a partir das DFP da CVM.

Cinco decisões estruturam esta etapa:

1. O exercício vem de DT_FIM_EXERC, não do nome do arquivo. Cada arquivo anual
   da CVM traz DOIS exercícios por empresa na coluna ORDEM_EXERC: ÚLTIMO, que é
   o ano de referência do arquivo, e PENÚLTIMO, que é o exercício anterior
   reapresentado. Como o PENÚLTIMO aparece primeiro, atribuir o ano pela pasta e
   colapsar a duplicidade pelo "primeiro que aparecer" desloca todo o painel em
   um exercício.

2. Os dois exercícios são lidos, e a deduplicação prefere o ÚLTIMO. Além de
   resolver a duplicidade pelo critério correto, isso usa o valor publicado na
   época e recupera exercícios sem entrega própria, como todo o ano de 2009.

3. ESCALA_MOEDA é normalizada para unidades. A coluna coexiste em MIL e UNIDADE;
   sem a conversão as magnitudes não são comparáveis entre empresas.

4. O lucro vem da DRE, não da DRA. A linha 4.01 da DRA deveria repetir o lucro
   do período, mas centenas de entregas a trazem zerada, o que transforma
   prejuízo em "não prejuízo" e distorce a definição do evento.

5. Valor contraditório não entra. Algumas entregas trazem a mesma conta com dois
   valores (um lucro de R$ 248 milhões e de −R$ 18,6 bilhões, por exemplo), sem
   indicar qual vale. O valor é descartado e a próxima entrega disponível é usada;
   se não houver, o exercício vira lacuna, que as janelas já sabem tratar.

Entrada : <RAW_DIR>/dfp_cia_aberta_<ANO>/dfp_cia_aberta_<TIPO>_con_<ANO>.csv
Saídas  : data/staging/dfp_contas_selecionadas.parquet
          data/mart/painel_contabil.parquet
"""

import argparse
import unicodedata

import pandas as pd

from config import (ANOS, DEMONSTRACOES, MART_DIR, RAW_DIR, ROOT,
                    STAGING_DIR, ULTIMO_EXERCICIO)

COLUNAS = [
    "CNPJ_CIA", "DENOM_CIA", "DT_REFER", "VERSAO", "ESCALA_MOEDA",
    "ORDEM_EXERC", "DT_INI_EXERC", "DT_FIM_EXERC", "CD_CONTA", "DS_CONTA", "VL_CONTA",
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
    if tipo == "DRE":
        # O código muda entre os planos de empresas, bancos e seguradoras.
        ds = _sem_acento(df["DS_CONTA"])
        lucro = ds.str.startswith("lucro") & ds.str.contains("consolidado do periodo")
        return df[lucro & cd.str.fullmatch(r"3\.\d+")].assign(CONTA="LUCRO_LIQ")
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

    # Reapresentações trazem o balanço de abertura (1º de janeiro), que não é exercício.
    abertura = (df["DT_FIM_EXERC"].dt.month == 1) & (df["DT_FIM_EXERC"].dt.day == 1)
    df = df[~abertura & (df["EXERCICIO"] <= ULTIMO_EXERCICIO)].copy()
    df["DIAS"] = (df["DT_FIM_EXERC"] - pd.to_datetime(df["DT_INI_EXERC"], errors="coerce")).dt.days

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
            "ORDEM", "VERSAO", "DT_REFER", "DT_FIM_EXERC", "DIAS"]
    return df[cols].reset_index(drop=True)


def descarta_conflitos(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Remove contas que a mesma entrega traz com valores diferentes."""
    entrega = ["CNPJ_CIA", "CONTA", "ORDEM", "DT_REFER", "VERSAO", "DT_FIM_EXERC", "DIAS"]
    conflito = df.groupby(entrega, dropna=False)["VALOR"].transform("nunique") > 1
    if verbose and conflito.any():
        print("Valores em conflito na mesma entrega, descartados:")
        casos = df[conflito].groupby(["DENOM_CIA", "EXERCICIO", "CONTA", "ORDEM"])["VALOR"].unique()
        for chave, valores in casos.items():
            print("  " + " | ".join(map(str, chave)) + ": "
                  + " ou ".join(f"{v:,.0f}" for v in valores))
    return df[~conflito].reset_index(drop=True)


def deduplica(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Resolve as múltiplas fontes para o mesmo (empresa, exercício, conta).

    Ordem de preferência: ÚLTIMO antes de PENÚLTIMO, fechamento mais recente no ano
    (há quem mude a data do exercício), data de referência, versão mais alta e, no
    resultado, o período mais longo. O ÚLTIMO é o exercício-alvo do arquivo e portanto a
    fonte primária; o PENÚLTIMO só é usado quando a companhia não tem entrega do
    próprio exercício.
    """
    df = df.copy()
    df["_prio_ordem"] = (df["ORDEM"] == "ULTIMO").astype(int)

    antes = len(df)
    df = (
        df.sort_values(["_prio_ordem", "DT_FIM_EXERC", "DT_REFER", "VERSAO", "DIAS"],
                       ascending=False, kind="stable")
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

    # Exercício sem alguma das três contas (valor em conflito e sem outra entrega) sai
    # do painel. A lacuna é tratada adiante; um lucro ausente seria lido como "sem prejuízo".
    incompletos = painel[["ATIVO_TOTAL", "PATRIMONIO_LIQ", "LUCRO_LIQ"]].isna().any(axis=1)
    if verbose:
        print(f"\nExercícios incompletos removidos: {incompletos.sum()}")
    painel = painel[~incompletos].copy()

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


def main(fonte: str = "csv") -> pd.DataFrame:
    print("=" * 70)
    print("NB00 — INGESTÃO E ENGENHARIA DE DADOS")
    print("=" * 70)

    if fonte == "lakehouse":
        from lakehouse import carrega_painel
        painel = carrega_painel(ULTIMO_EXERCICIO)
        painel.to_parquet(MART_DIR / "painel_contabil.parquet", index=False)
        print(f"Salvo: {(MART_DIR / 'painel_contabil.parquet').relative_to(ROOT).as_posix()}")
        return painel

    staging = carrega_staging()
    staging.to_parquet(STAGING_DIR / "dfp_contas_selecionadas.parquet", index=False)

    painel = monta_painel(deduplica(descarta_conflitos(staging)))
    painel.to_parquet(MART_DIR / "painel_contabil.parquet", index=False)

    print(f"\nSalvo: {(STAGING_DIR / 'dfp_contas_selecionadas.parquet').relative_to(ROOT).as_posix()}")
    print(f"Salvo: {(MART_DIR / 'painel_contabil.parquet').relative_to(ROOT).as_posix()}")
    return painel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monta o painel contábil.")
    parser.add_argument("--fonte", choices=("csv", "lakehouse"), default="csv",
                        help="csv: arquivos da CVM (padrão); lakehouse: gold.painel_risco")
    main(parser.parse_args().fonte)

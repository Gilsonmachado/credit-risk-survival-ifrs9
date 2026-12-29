"""
NB02 — Definição do evento em dois estágios e diagnóstico de reversibilidade.

Os critérios espelham o framework IFRS 9:

    Stage 2 — distress recuperável
        PL < 0  E  (prejuízo em 2 exercícios consecutivos
                    OU  PL/Ativo < 5% em 2 exercícios consecutivos)

    Stage 3 — insolvência estrutural
        PL < 0  E  prejuízo em 3 exercícios consecutivos  E  PL/Ativo < -10%

    Hierarquia: Stage 3 prevalece sobre Stage 2.

Duas decisões desta etapa:

1. Janelas cientes de lacuna. Os critérios exigem exercícios CONSECUTIVOS, e
   .rolling(k) é posicional: se uma empresa não reporta 2015, os exercícios 2014
   e 2016 passam a contar como consecutivos. Cerca de 2% das empresas do painel têm
   lacuna. Aqui a defasagem é feita por exercício, então uma lacuna produz
   ausência — não um falso consecutivo.

2. Nenhuma winsorização nesta etapa. Os índices saem crus. Todo recorte que
   depende de estimativa (winsorização, quartis) é feito dentro do treino, no
   módulo de modelagem, para não vazar o período de teste.

Entrada : data/mart/painel_contabil.parquet
Saída   : data/mart/painel_eventos.parquet
"""

import pandas as pd

from config import (ATIVO_MINIMO, MART_DIR, ROOT, STAGE2_PL_RATIO_MAX,
                    STAGE3_PL_RATIO_MAX)

CHAVE = ["CNPJ_CIA", "EXERCICIO"]


def defasa(df: pd.DataFrame, coluna: str, k: int) -> pd.Series:
    """
    Valor de `coluna` no exercício t-k da mesma empresa.

    Diferente de .shift(k), que é posicional, aqui a busca é pelo exercício
    exato. Se o exercício t-k não existe no painel, o resultado é NaN — o que
    impede tratar uma lacuna como ano consecutivo.
    """
    serie = df.set_index(CHAVE)[coluna]
    alvo = pd.MultiIndex.from_arrays(
        [df["CNPJ_CIA"], df["EXERCICIO"] - k], names=CHAVE
    )
    return serie.reindex(alvo).to_numpy()


def constroi_indices(painel: pd.DataFrame) -> pd.DataFrame:
    """Índices contábeis crus, sem winsorização."""
    df = painel.sort_values(CHAVE).reset_index(drop=True).copy()

    df["PL_RATIO"] = df["PATRIMONIO_LIQ"] / df["ATIVO_TOTAL"]
    df["ROA"] = df["LUCRO_LIQ"] / df["ATIVO_TOTAL"]
    df["PREJUIZO"] = (df["LUCRO_LIQ"] < 0).astype("Int64")
    df["PL_NEGATIVO"] = (df["PATRIMONIO_LIQ"] < 0).astype("Int64")
    df["PL_RATIO_BAIXO"] = (df["PL_RATIO"] < STAGE2_PL_RATIO_MAX).astype("Int64")

    # Filtro de materialidade e de estrutura de capital. Ver nota em config.py:
    # holdings pré-operacionais têm balanço nominal e geram índices extremos sem
    # significado econômico; empresa sem passivo de terceiros não é sujeito de
    # risco de crédito.
    valida = (
        (df["ATIVO_TOTAL"] >= ATIVO_MINIMO)
        & (df["PASSIVO_TOTAL"] > 0)
        & df["PL_RATIO"].notna()
    )
    n = int((~valida).sum())
    if n:
        print(f"Filtro de materialidade: removidas {n} linhas ({n / len(df):.2%}) "
              f"— ativo < R$ {ATIVO_MINIMO:,.0f}, passivo <= 0 ou índice indefinido")
    return df[valida].reset_index(drop=True)


def marca_estagios(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Aplica os critérios de Stage 2 e Stage 3 com janelas cientes de lacuna."""
    df = df.copy()

    prej_1 = defasa(df, "PREJUIZO", 1)
    prej_2 = defasa(df, "PREJUIZO", 2)
    baixo_1 = defasa(df, "PL_RATIO_BAIXO", 1)

    df["PREJUIZO_2ANOS"] = ((df["PREJUIZO"] == 1) & (prej_1 == 1)).astype(int)
    df["PREJUIZO_3ANOS"] = (
        (df["PREJUIZO"] == 1) & (prej_1 == 1) & (prej_2 == 1)
    ).astype(int)
    df["PL_RATIO_BAIXO_2ANOS"] = (
        (df["PL_RATIO_BAIXO"] == 1) & (baixo_1 == 1)
    ).astype(int)

    df["STAGE_3"] = (
        (df["PATRIMONIO_LIQ"] < 0)
        & (df["PREJUIZO_3ANOS"] == 1)
        & (df["PL_RATIO"] < STAGE3_PL_RATIO_MAX)
    ).astype(int)

    df["STAGE_2"] = (
        (df["PATRIMONIO_LIQ"] < 0)
        & ((df["PREJUIZO_2ANOS"] == 1) | (df["PL_RATIO_BAIXO_2ANOS"] == 1))
    ).astype(int)

    df.loc[df["STAGE_3"] == 1, "STAGE_2"] = 0          # hierarquia
    df["EVENTO"] = ((df["STAGE_2"] == 1) | (df["STAGE_3"] == 1)).astype(int)

    if verbose:
        print(f"\nTaxa por observação empresa-exercício:")
        print(f"  Stage 2 — distress:   {df['STAGE_2'].mean():6.1%}  ({df['STAGE_2'].sum()} obs)")
        print(f"  Stage 3 — insolvência:{df['STAGE_3'].mean():6.1%}  ({df['STAGE_3'].sum()} obs)")
        print(f"  Qualquer estágio:     {df['EVENTO'].mean():6.1%}")
        print(f"\nEmpresas que atingem cada estágio ao menos uma vez:")
        for c in ("STAGE_2", "STAGE_3"):
            n = df.loc[df[c] == 1, "CNPJ_CIA"].nunique()
            print(f"  {c}: {n} de {df.CNPJ_CIA.nunique()} ({n / df.CNPJ_CIA.nunique():.1%})")
    return df


def reversibilidade(df: pd.DataFrame, coluna: str) -> dict:
    """
    Separa reversão real de reversão aparente.

    Reversão real     — a empresa sai do estágio e não entra em nenhum outro.
    Reversão aparente — sai do estágio mas migra para o outro; a situação
                        financeira não melhorou, apenas mudou de critério.

    Esta distinção é o que valida o Stage 3 como proxy de insolvência: se a
    maior parte das saídas fosse real, o critério seria frouxo.
    """
    s2_prox = defasa(df, "STAGE_2", -1)
    s3_prox = defasa(df, "STAGE_3", -1)

    em_evento = df[coluna] == 1
    tem_prox = pd.notna(s2_prox) & pd.notna(s3_prox)
    base = em_evento & tem_prox
    n = int(base.sum())
    if n == 0:
        return {"n": 0}

    s2n, s3n = s2_prox[base], s3_prox[base]
    proprio = (s2n if coluna == "STAGE_2" else s3n)

    saiu_do_estagio = proprio == 0
    real = (saiu_do_estagio & (s2n == 0) & (s3n == 0)).mean()
    aparente = (saiu_do_estagio & ((s2n == 1) | (s3n == 1))).mean()

    return {
        "n": n,
        "reversao_real": float(real),
        "reversao_aparente": float(aparente),
        "permanece": float(1 - real - aparente),
    }


def main() -> pd.DataFrame:
    print("=" * 70)
    print("NB02 — DEFINIÇÃO DO EVENTO EM DOIS ESTÁGIOS")
    print("=" * 70)

    painel = pd.read_parquet(MART_DIR / "painel_contabil.parquet")
    df = marca_estagios(constroi_indices(painel))

    print("\n" + "-" * 70)
    print("DIAGNÓSTICO DE REVERSIBILIDADE")
    print("-" * 70)
    print(f"{'Estágio':<12} {'n':>6} {'real':>9} {'aparente':>10} {'permanece':>11}")
    for nome, col in (("Stage 2", "STAGE_2"), ("Stage 3", "STAGE_3")):
        r = reversibilidade(df, col)
        print(f"{nome:<12} {r['n']:>6} {r['reversao_real']:>8.1%} "
              f"{r['reversao_aparente']:>10.1%} {r['permanece']:>11.1%}")

    df.to_parquet(MART_DIR / "painel_eventos.parquet", index=False)
    print(f"\nSalvo: {(MART_DIR / 'painel_eventos.parquet').relative_to(ROOT).as_posix()}  ({df.shape[0]:,} × {df.shape[1]})")
    return df


if __name__ == "__main__":
    main()

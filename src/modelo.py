"""
NB03 e NB04 — Cox com covariáveis variantes no tempo e validação temporal.

O painel é mantido em formato de processo de contagem — uma linha por
empresa-exercício em risco:

    covariáveis em t  =  agregado da janela [t-3, t-1]     (estritamente passado)
    evento em t       =  a empresa entra no estágio em t
    a empresa sai do conjunto de risco no primeiro evento

Por que não o desenho clássico, de uma linha por empresa com covariáveis basais.
Nesta base o evento é definido sobre as MESMAS contas que alimentam as
covariáveis — PL_RATIO, ROA e PREJUIZO. Se a janela de covariáveis alcança o
exercício do evento, o preditor passa a conter a resposta; e mais da metade das
empresas com evento no Stage 2 entra no estágio antes do terceiro exercício
observado, de modo que uma janela ancorada no início da observação alcançaria o
evento com frequência. A janela terminar em t-1 é o que impede isso.

O formato também torna o corte temporal correto sem esforço: como cada linha
carrega seu próprio exercício, filtrar por ano basta — eventos posteriores ao
corte não existem nas linhas de treino e ficam corretamente censurados. E como a
empresa deixa o conjunto de risco no primeiro evento, não há linha pós-evento
para contaminar a avaliação.

Entrada : data/mart/painel_eventos.parquet
Saídas  : data/mart/person_period.parquet
          data/mart/coeficientes.parquet
"""

import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from config import (JANELA, MART_DIR, MIN_HIST, N_BOOT, N_BOOT_PAREADO,
                    PENALIZER, ROOT, SEED, WINSOR)
from eventos import defasa

COVARIAVEIS = ["PL_RATIO_JAN", "ROA_JAN", "PREJUIZO_FREQ_JAN"]


# ---------------------------------------------------------------------------
# 1. Construção do painel em formato de processo de contagem
# ---------------------------------------------------------------------------

def _media_janela(mat: np.ndarray) -> np.ndarray:
    """
    Média por coluna ignorando ausências, sem avisar em colunas inteiramente
    ausentes — nesses casos devolve NaN, e a linha é descartada pelo filtro de
    histórico mínimo mais adiante.
    """
    cnt = np.sum(~np.isnan(mat), axis=0)
    soma = np.nansum(mat, axis=0)
    out = np.full(mat.shape[1], np.nan)
    np.divide(soma, cnt, out=out, where=cnt > 0)
    return out


def monta_person_period(df: pd.DataFrame, stage: str, verbose: bool = True) -> pd.DataFrame:
    """
    Uma linha por empresa-exercício em risco, com covariáveis defasadas.

    A janela de covariáveis cobre [t-JANELA, t-1] e exige ao menos MIN_HIST
    exercícios presentes. Como a janela termina em t-1, nenhuma informação do
    ano do evento entra no preditor.
    """
    df = df.sort_values(["CNPJ_CIA", "EXERCICIO"]).reset_index(drop=True).copy()

    # Agregados da janela estritamente anterior, montados por defasagem explícita
    # (não posicional), de modo que lacunas no painel não sejam preenchidas.
    lags_pl, lags_roa, lags_prej = [], [], []
    for k in range(1, JANELA + 1):
        lags_pl.append(defasa(df, "PL_RATIO", k))
        lags_roa.append(defasa(df, "ROA", k))
        lags_prej.append(defasa(df, "PREJUIZO", k))

    pl = np.vstack(lags_pl).astype(float)
    roa = np.vstack(lags_roa).astype(float)
    prej = np.vstack(lags_prej).astype(float)

    df["PL_RATIO_JAN"] = _media_janela(pl)
    df["ROA_JAN"] = _media_janela(roa)
    df["PREJUIZO_FREQ_JAN"] = _media_janela(prej)
    df["N_HIST"] = np.sum(~np.isnan(pl), axis=0)

    # Indicadores binários do exercício anterior, para a linha de base de
    # persistência: mede quanto do poder discriminante vem apenas de "a empresa
    # já estava mal no ano passado", sem nenhuma informação contínua.
    df["PL_NEG_LAG1"] = pd.Series(defasa(df, "PL_NEGATIVO", 1)).astype(float).to_numpy()
    df["PREJ_LAG1"] = pd.Series(defasa(df, "PREJUIZO", 1)).astype(float).to_numpy()

    # Só entra no conjunto de risco quem tem histórico suficiente.
    pp = df[df["N_HIST"] >= MIN_HIST].dropna(subset=COVARIAVEIS).copy()

    # Trunca cada empresa no primeiro evento do estágio: depois disso ela não
    # está mais em risco, e as observações seguintes descrevem o pós-evento.
    ano_evento = (
        pp[pp[stage] == 1].groupby("CNPJ_CIA")["EXERCICIO"].min().rename("ANO_EVENTO")
    )
    pp = pp.join(ano_evento, on="CNPJ_CIA")
    pp = pp[pp["ANO_EVENTO"].isna() | (pp["EXERCICIO"] <= pp["ANO_EVENTO"])].copy()

    # Eixo de tempo: exercícios desde a entrada da empresa no conjunto de risco.
    entrada = pp.groupby("CNPJ_CIA")["EXERCICIO"].transform("min")
    pp["ENTRADA"] = entrada
    pp["START"] = pp["EXERCICIO"] - entrada
    pp["STOP"] = pp["START"] + 1
    pp["EVENT"] = pp[stage].astype(int)

    if verbose:
        n_emp = pp.CNPJ_CIA.nunique()
        n_ev = pp.EVENT.sum()
        print(f"  linhas em risco: {len(pp):,} | empresas: {n_emp} | eventos: {n_ev}")
        print(f"  taxa de evento por linha-ano: {pp.EVENT.mean():.2%}")
        print(f"  exercícios: {pp.EXERCICIO.min()}–{pp.EXERCICIO.max()}")
    return pp


def winsoriza(treino: pd.DataFrame, *frames: pd.DataFrame) -> tuple:
    """
    Winsoriza as covariáveis contínuas com limites estimados SOMENTE no treino.

    Usar quantis do painel completo faria o pré-processamento do treino depender
    do período de teste — vazamento silencioso, porque não passa por nenhuma
    variável de resposta.
    """
    limites = {}
    for col in ("PL_RATIO_JAN", "ROA_JAN"):
        limites[col] = (treino[col].quantile(WINSOR[0]), treino[col].quantile(WINSOR[1]))

    def aplica(d):
        d = d.copy()
        for col, (lo, hi) in limites.items():
            d[col] = d[col].clip(lo, hi)
        return d

    return (aplica(treino), *[aplica(f) for f in frames]), limites


# ---------------------------------------------------------------------------
# 2. Ajuste e diagnóstico
# ---------------------------------------------------------------------------

def ajusta(pp: pd.DataFrame, strata: list | None = None) -> CoxTimeVaryingFitter:
    """Cox de processo de contagem com penalização L2."""
    cols = ["CNPJ_CIA", "START", "STOP", "EVENT"] + COVARIAVEIS + (strata or [])
    ctv = CoxTimeVaryingFitter(penalizer=PENALIZER)
    ctv.fit(
        pp[cols], id_col="CNPJ_CIA", start_col="START", stop_col="STOP",
        event_col="EVENT", strata=strata, show_progress=False,
    )
    return ctv


def testa_ph(pp: pd.DataFrame) -> pd.DataFrame:
    """
    Testa proporcionalidade dos hazards por interação com log do tempo.

    Cada covariável recebe um termo de interação com log(tempo): coeficiente
    significativo indica efeito que varia ao longo do tempo, isto é, violação da
    premissa. O teste roda ANTES de qualquer decisão de estratificação, para que
    a decisão seja justificada pelo dado e não pelo hábito.
    """
    aug = pp.copy()
    logt = np.log(aug["STOP"].clip(lower=1))
    termos = []
    for c in COVARIAVEIS:
        nome = f"{c}_x_logT"
        aug[nome] = aug[c] * logt
        termos.append(nome)

    cols = ["CNPJ_CIA", "START", "STOP", "EVENT"] + COVARIAVEIS + termos
    ctv = CoxTimeVaryingFitter(penalizer=PENALIZER)
    ctv.fit(aug[cols], id_col="CNPJ_CIA", start_col="START", stop_col="STOP",
            event_col="EVENT", show_progress=False)

    res = ctv.summary.loc[termos, ["coef", "se(coef)", "z", "p"]].copy()
    res.index = [t.replace("_x_logT", "") for t in res.index]
    res["viola_PH"] = res["p"] < 0.05
    return res


def estratifica(treino: pd.DataFrame, teste: pd.DataFrame, ph: pd.DataFrame) -> list | None:
    """Se PL_RATIO_JAN viola a proporcionalidade, cria quartis dele com cortes do treino."""
    if not ph.loc["PL_RATIO_JAN", "viola_PH"]:
        return None
    q = treino["PL_RATIO_JAN"].quantile([.25, .5, .75]).to_numpy()
    for d in (treino, teste):
        d["PL_RATIO_Q"] = pd.cut(d["PL_RATIO_JAN"], bins=[-np.inf, *q, np.inf],
                                 labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)
    return ["PL_RATIO_Q"]


# ---------------------------------------------------------------------------
# 3. Benchmark e avaliação
# ---------------------------------------------------------------------------

def benchmark_logistica(treino: pd.DataFrame, teste: pd.DataFrame) -> dict:
    """
    Sobrevivência em tempo discreto — logística agrupada sobre as mesmas linhas.

    Este é o benchmark comparável para o formato de processo de contagem: mesma
    unidade de observação, mesmas covariáveis, mais um termo de duração, ajustado
    no treino e avaliado no teste. Comparar contra um modelo ajustado e avaliado
    na mesma amostra infla o benchmark e esvazia a comparação.
    """
    feat = COVARIAVEIS + ["STOP"]
    esc = StandardScaler().fit(treino[feat])
    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    lr.fit(esc.transform(treino[feat]), treino["EVENT"])
    return {
        "treino": roc_auc_score(treino["EVENT"], lr.predict_proba(esc.transform(treino[feat]))[:, 1]),
        "teste": roc_auc_score(teste["EVENT"], lr.predict_proba(esc.transform(teste[feat]))[:, 1]),
        "score_teste": lr.predict_proba(esc.transform(teste[feat]))[:, 1],
    }


def baseline_persistencia(treino: pd.DataFrame, teste: pd.DataFrame) -> dict:
    """
    Linha de base ingênua: só "como a empresa estava no exercício anterior".

    Duas variáveis binárias defasadas — PL negativo e prejuízo em t-1. Sem
    índices contínuos, sem janela, sem duração. Serve para separar o que o
    modelo realmente acrescenta daquilo que é simples persistência do estado
    contábil: o evento é definido sobre as mesmas contas, e um balanço ruim em
    t-1 tende a continuar ruim em t. Sem esta comparação, um AUC alto pode ser
    lido como poder preditivo quando é apenas autocorrelação.
    """
    feat = ["PL_NEG_LAG1", "PREJ_LAG1"]
    tr = treino.dropna(subset=feat)
    te = teste.dropna(subset=feat)

    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    lr.fit(tr[feat], tr["EVENT"])
    score_te = lr.predict_proba(te[feat])[:, 1]

    return {
        "treino": roc_auc_score(tr["EVENT"], lr.predict_proba(tr[feat])[:, 1]),
        "y_teste": te["EVENT"].to_numpy(),
        "score_teste": score_te,
        "linhas_teste": teste[feat].notna().all(axis=1).to_numpy(),
        "auc_pl_isolado": roc_auc_score(te["EVENT"], te["PL_NEG_LAG1"]),
    }


def ajusta_com_interacao(pp: pd.DataFrame, violam: list) -> tuple:
    """
    Reajusta incluindo interação com log do tempo para as covariáveis que
    violaram a premissa de proporcionalidade.

    Serve para medir se a violação afeta as conclusões. Se a discriminação não
    muda materialmente, a violação é documentada como limitação e o modelo
    parcimonioso permanece como principal — estratificar ou complicar o modelo
    sem ganho mensurável só reduz a interpretabilidade.
    """
    aug = pp.copy()
    logt = np.log(aug["STOP"].clip(lower=1))
    termos = []
    for c in violam:
        nome = f"{c}_x_logT"
        aug[nome] = aug[c] * logt
        termos.append(nome)

    cols = ["CNPJ_CIA", "START", "STOP", "EVENT"] + COVARIAVEIS + termos
    ctv = CoxTimeVaryingFitter(penalizer=PENALIZER)
    ctv.fit(aug[cols], id_col="CNPJ_CIA", start_col="START", stop_col="STOP",
            event_col="EVENT", show_progress=False)
    return ctv, termos


def auc_bootstrap(y: np.ndarray, score: np.ndarray, n: int = N_BOOT) -> tuple:
    """IC 95% do AUC por reamostragem com reposição."""
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(y)):
            continue
        vals.append(roc_auc_score(y[idx], score[idx]))
    v = np.array(vals)
    return float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def _auc_postos(y: np.ndarray, score: np.ndarray) -> float:
    """AUC pela soma de postos; igual ao roc_auc_score, bem mais rápido no bootstrap."""
    n1 = y.sum()
    return (rankdata(score)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def ganho_auc_pareado(teste: pd.DataFrame, score_a: np.ndarray, score_b: np.ndarray,
                      n: int = N_BOOT_PAREADO) -> dict:
    """
    Diferença de AUC entre dois modelos, com IC 95%, nas mesmas linhas de teste.

    Comparar se dois ICs isolados se sobrepõem ignora que os modelos erram nas
    mesmas empresas; o que importa é o IC da diferença. A reamostragem é por
    empresa, e não por linha, porque os exercícios de uma empresa são correlacionados.
    """
    rng = np.random.default_rng(SEED)
    y = teste["EVENT"].to_numpy()
    grupos = list(teste.reset_index(drop=True).groupby("CNPJ_CIA").indices.values())
    difs = []
    for _ in range(n):
        idx = np.concatenate([grupos[i] for i in rng.integers(0, len(grupos), len(grupos))])
        if y[idx].sum() in (0, len(idx)):
            continue
        difs.append(_auc_postos(y[idx], score_a[idx]) - _auc_postos(y[idx], score_b[idx]))
    lo, hi = np.percentile(difs, [2.5, 97.5])
    return {
        "dif": float(roc_auc_score(y, score_a) - roc_auc_score(y, score_b)),
        "ic": (float(lo), float(hi)),
        "significativo": bool(lo > 0 or hi < 0),
    }


def auc_por_ano(teste: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    """AUC exercício a exercício — verifica se o poder discriminante é estável."""
    d = teste.assign(SCORE=score)
    linhas = []
    for ano, g in d.groupby("EXERCICIO"):
        if g.EVENT.nunique() < 2:
            linhas.append({"EXERCICIO": ano, "N": len(g), "EVENTOS": int(g.EVENT.sum()), "AUC": np.nan})
            continue
        linhas.append({
            "EXERCICIO": ano, "N": len(g), "EVENTOS": int(g.EVENT.sum()),
            "AUC": roc_auc_score(g.EVENT, g.SCORE),
        })
    return pd.DataFrame(linhas)


def calibracao(teste: pd.DataFrame, score: np.ndarray, limites_treino: np.ndarray) -> pd.DataFrame:
    """
    Taxa de evento observada por faixa de risco, com cortes vindos do treino.

    As linhas do conjunto de risco terminam no primeiro evento, então nenhuma
    observação pós-evento entra aqui. Isso importa: depois do default os índices
    contábeis ficam arrasados, e incluir esses exercícios encheria a faixa
    crítica de eventos já ocorridos, inflando a taxa observada.
    """
    faixa = pd.cut(
        score, bins=[-np.inf, *limites_treino, np.inf],
        labels=["Baixo", "Moderado", "Alto", "Crítico"],
    )
    d = teste.assign(FAIXA=faixa)
    return (
        d.groupby("FAIXA", observed=True)["EVENT"]
        .agg(N="size", EVENTOS="sum", TAXA="mean")
        .reset_index()
    )


# ---------------------------------------------------------------------------
# 4. Execução
# ---------------------------------------------------------------------------

def avalia_stage(painel: pd.DataFrame, stage: str, ano_corte: int) -> dict:
    nome = "Stage 2 — distress" if stage == "STAGE_2" else "Stage 3 — insolvência"
    print("\n" + "=" * 70)
    print(f"{nome}   |   corte temporal em {ano_corte}")
    print("=" * 70)

    pp = monta_person_period(painel, stage)

    treino = pp[pp.EXERCICIO <= ano_corte].copy()
    teste = pp[pp.EXERCICIO > ano_corte].copy()
    (treino, teste), _ = winsoriza(treino, teste)

    print(f"\n  treino {treino.EXERCICIO.min()}–{treino.EXERCICIO.max()}: "
          f"{len(treino):,} linhas, {int(treino.EVENT.sum())} eventos, {treino.CNPJ_CIA.nunique()} empresas")
    print(f"  teste  {teste.EXERCICIO.min()}–{teste.EXERCICIO.max()}: "
          f"{len(teste):,} linhas, {int(teste.EVENT.sum())} eventos, {teste.CNPJ_CIA.nunique()} empresas")

    print("\n  --- Premissa de proporcionalidade (interação com log do tempo) ---")
    ph = testa_ph(treino)
    for cov, row in ph.iterrows():
        marca = "VIOLA" if row.viola_PH else "ok"
        print(f"    {cov:<20} z={row.z:+7.3f}  p={row.p:.4f}   {marca}")

    strata = estratifica(treino, teste, ph)
    if strata:
        print("    -> PL_RATIO_JAN estratificado em quartis do treino")

    cox = ajusta(treino, strata=strata)
    print("\n  --- Coeficientes do Cox (treino) ---")
    s = cox.summary[["coef", "exp(coef)", "se(coef)", "z", "p"]]
    print(s.to_string(float_format=lambda x: f"{x:9.4f}"))

    cols_pred = COVARIAVEIS + (strata or [])
    score_tr = cox.predict_partial_hazard(treino[cols_pred]).to_numpy()
    score_te = cox.predict_partial_hazard(teste[cols_pred]).to_numpy()

    auc_tr = roc_auc_score(treino.EVENT, score_tr)
    auc_te, lo, hi = auc_bootstrap(teste.EVENT.to_numpy(), score_te)
    log = benchmark_logistica(treino, teste)

    base = baseline_persistencia(treino, teste)
    ba, bl, bh = auc_bootstrap(base["y_teste"], base["score_teste"])
    la, ll, lh = auc_bootstrap(teste.EVENT.to_numpy(), log["score_teste"])

    print("\n  --- Discriminação: evento no exercício seguinte ---")
    print(f"    {'modelo':<30} {'AUC treino':>11} {'AUC teste':>11} {'IC 95% teste':>20}")
    print(f"    {'Cox (proc. de contagem)':<30} {auc_tr:>11.3f} {auc_te:>11.3f}   [{lo:.3f} – {hi:.3f}]")
    print(f"    {'Logística tempo discreto':<30} {log['treino']:>11.3f} {la:>11.3f}   [{ll:.3f} – {lh:.3f}]")
    print(f"    {'Persistência (2 dummies t-1)':<30} {base['treino']:>11.3f} {ba:>11.3f}   [{bl:.3f} – {bh:.3f}]")
    print(f"    {'PL negativo em t-1, isolado':<30} {'—':>11} {base['auc_pl_isolado']:>11.3f}")

    m = base["linhas_teste"]
    ganho_log = ganho_auc_pareado(teste, score_te, log["score_teste"])
    ganho_base = ganho_auc_pareado(teste[m], score_te[m], base["score_teste"])
    log_base = ganho_auc_pareado(teste[m], log["score_teste"][m], base["score_teste"])
    print("\n  --- Diferença de AUC no teste, pareada, reamostrando empresas ---")
    for rotulo, g in (("Cox − logística", ganho_log), ("Cox − persistência", ganho_base),
                      ("Logística − persistência", log_base)):
        print(f"    {rotulo:<26} {g['dif']:+.3f}   [{g['ic'][0]:+.3f} – {g['ic'][1]:+.3f}]"
              f"   {'significativa' if g['significativo'] else 'não significativa'}")

    violam = ph.index[ph.viola_PH].tolist()
    auc_int = np.nan
    if violam:
        cox_int, termos = ajusta_com_interacao(treino, violam)
        aug_te = teste.copy()
        logt_te = np.log(aug_te["STOP"].clip(lower=1))
        for c in violam:
            aug_te[f"{c}_x_logT"] = aug_te[c] * logt_te
        auc_int = roc_auc_score(
            aug_te.EVENT,
            cox_int.predict_partial_hazard(aug_te[COVARIAVEIS + termos]).to_numpy(),
        )
        print(f"\n    Cox com interação tempo × {', '.join(violam)}: AUC teste {auc_int:.3f}")
        print(f"    diferença vs modelo parcimonioso: {auc_int - auc_te:+.3f}")

    print("\n  --- AUC por exercício de teste ---")
    print("    " + auc_por_ano(teste, score_te).to_string(index=False).replace("\n", "\n    "))

    cortes = np.quantile(score_tr, [0.33, 0.66, 0.90])
    print("\n  --- Calibração no teste (cortes definidos no treino) ---")
    cal = calibracao(teste, score_te, cortes)
    cal["TAXA"] = cal["TAXA"].map(lambda x: f"{x:.1%}")
    print("    " + cal.to_string(index=False).replace("\n", "\n    "))

    return {
        "stage": stage, "pp": pp, "cox": cox, "strata": strata, "ph": ph,
        "auc_treino": auc_tr, "auc_teste": auc_te, "ic_teste": (lo, hi),
        "auc_log_teste": la, "ic_log": (ll, lh), "ganho_log": ganho_log,
        "auc_base_teste": ba, "ic_base": (bl, bh), "ganho_base": ganho_base,
        "ganho_log_base": log_base, "auc_pl_isolado": base["auc_pl_isolado"],
        "auc_interacao": auc_int, "violam_ph": violam,
        "calibracao": cal,
        "auc_ano": auc_por_ano(teste, score_te),
        "n_treino": len(treino), "n_teste": len(teste),
        "ev_treino": int(treino.EVENT.sum()), "ev_teste": int(teste.EVENT.sum()),
    }


def main(ano_corte: int | None = None) -> dict:
    from config import ANO_CORTE
    ano_corte = ANO_CORTE if ano_corte is None else ano_corte

    print("=" * 70)
    print("NB03/NB04 — COX VARIANTE NO TEMPO E VALIDAÇÃO TEMPORAL")
    print("=" * 70)

    painel = pd.read_parquet(MART_DIR / "painel_eventos.parquet")
    res = {s: avalia_stage(painel, s, ano_corte) for s in ("STAGE_2", "STAGE_3")}

    coefs = pd.concat(
        [r["cox"].summary.assign(STAGE=s) for s, r in res.items()]
    ).reset_index().rename(columns={"index": "covariavel"})
    coefs.to_parquet(MART_DIR / "coeficientes.parquet", index=False)

    pp = pd.concat([r["pp"].assign(STAGE=s) for s, r in res.items()], ignore_index=True)
    pp.to_parquet(MART_DIR / "person_period.parquet", index=False)
    print(f"\nSalvo: {(MART_DIR / 'person_period.parquet').relative_to(ROOT).as_posix()}")
    print(f"Salvo: {(MART_DIR / 'coeficientes.parquet').relative_to(ROOT).as_posix()}")
    return res


if __name__ == "__main__":
    main()

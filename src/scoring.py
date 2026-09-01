"""
NB05 — Score, ranking, antecipação e trajetórias de deterioração.

O modelo usado aqui é reajustado sobre o painel completo, porque o objetivo é
operacional: ranquear as empresas no exercício mais recente. Todas as métricas
de desempenho reportadas no projeto vêm do corte temporal do NB04 — nunca deste
módulo.

A curva de antecipação é honesta por construção: as linhas do conjunto de risco
terminam no primeiro evento, então o score em "t-k anos antes do evento" nunca
contém informação posterior ao evento.

Entrada : data/mart/painel_eventos.parquet
Saídas  : data/mart/ranking.parquet
          data/mart/trajetorias.parquet
          reports/figuras/*.png
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy import stats

from config import FIG_DIR, MART_DIR, WINSOR
from modelo import COVARIAVEIS, ajusta, monta_person_period

CORES = {"STAGE_2": "#EF9F27", "STAGE_3": "#E24B4A"}
ROTULOS = {"STAGE_2": "Stage 2 — distress", "STAGE_3": "Stage 3 — insolvência"}
FAIXAS = ["Baixo", "Moderado", "Alto", "Crítico"]


def _estilo(ax, titulo="", xlabel="", ylabel=""):
    ax.set_title(titulo, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax


def pontua(painel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Ajusta os dois modelos no painel completo e devolve o score por linha-ano."""
    partes, modelos = [], {}
    for stage in ("STAGE_2", "STAGE_3"):
        pp = monta_person_period(painel, stage, verbose=False)
        for col in ("PL_RATIO_JAN", "ROA_JAN"):
            lo, hi = pp[col].quantile(WINSOR[0]), pp[col].quantile(WINSOR[1])
            pp[col] = pp[col].clip(lo, hi)

        cox = ajusta(pp)
        modelos[stage] = cox
        pp["SCORE"] = cox.predict_partial_hazard(pp[COVARIAVEIS]).to_numpy()
        pp["SCORE_PCT"] = pp["SCORE"].rank(pct=True) * 100
        partes.append(pp.assign(STAGE=stage))
    return pd.concat(partes, ignore_index=True), modelos


def monta_ranking(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Score combinado 40% Stage 2 + 60% Stage 3 e faixa de risco por exercício.

    O peso maior no Stage 3 reflete a severidade: insolvência estrutural pesa
    mais que distress recuperável na decisão de provisionamento.
    """
    largo = (
        scores.pivot_table(index=["CNPJ_CIA", "DENOM_CIA", "EXERCICIO"],
                           columns="STAGE", values="SCORE_PCT")
        .reset_index().rename_axis(columns=None)
        .dropna(subset=["STAGE_2", "STAGE_3"])
    )
    largo["SCORE_FINAL"] = 0.4 * largo["STAGE_2"] + 0.6 * largo["STAGE_3"]

    # A faixa é atribuída dentro de cada exercício, para que o ranking seja
    # comparável ano a ano mesmo com mudança na composição da amostra.
    largo["FAIXA"] = (
        largo.groupby("EXERCICIO")["SCORE_FINAL"]
        .transform(lambda s: pd.qcut(s.rank(method="first"), q=[0, .33, .66, .90, 1.0],
                                     labels=FAIXAS))
    )
    return largo.sort_values(["EXERCICIO", "SCORE_FINAL"], ascending=[True, False])


def trajetorias(ranking: pd.DataFrame, min_anos: int = 5) -> pd.DataFrame:
    """
    Empresas em deterioração contínua, por regressão linear do score no tempo.

    Critério triplo: inclinação positiva, R² >= 0,5 e p < 0,05. Exige o mínimo de
    exercícios para que a regressão tenha graus de liberdade suficientes.
    """
    linhas = []
    for (cnpj, nome), g in ranking.groupby(["CNPJ_CIA", "DENOM_CIA"]):
        if len(g) < min_anos:
            continue
        r = stats.linregress(g["EXERCICIO"], g["SCORE_FINAL"])
        if r.slope > 0 and r.rvalue**2 >= 0.5 and r.pvalue < 0.05:
            linhas.append({
                "CNPJ_CIA": cnpj, "DENOM_CIA": nome, "N_ANOS": len(g),
                "SLOPE": r.slope, "R2": r.rvalue**2, "P_VALOR": r.pvalue,
                "SCORE_FINAL_ULTIMO": g.sort_values("EXERCICIO")["SCORE_FINAL"].iloc[-1],
            })
    return pd.DataFrame(linhas).sort_values("SLOPE", ascending=False)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def fig_kaplan_meier(painel: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, stage in zip(axes, ("STAGE_2", "STAGE_3")):
        pp = monta_person_period(painel, stage, verbose=False)
        por_emp = pp.groupby("CNPJ_CIA").agg(T=("STOP", "max"), E=("EVENT", "max"))
        kmf = KaplanMeierFitter().fit(por_emp["T"], por_emp["E"], label=ROTULOS[stage])
        kmf.plot_survival_function(ax=ax, color=CORES[stage], linewidth=2, ci_alpha=0.15)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
        _estilo(ax, ROTULOS[stage], "Exercícios desde a entrada no conjunto de risco",
                "Probabilidade de não ter entrado")
        ax.legend(fontsize=8)
    fig.suptitle("Kaplan-Meier por estágio (IC 95%)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_kaplan_meier.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_coeficientes(res: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    for ax, (stage, r) in zip(axes, res.items()):
        s = r["cox"].summary
        y = np.arange(len(s))
        ax.errorbar(s["coef"], y, xerr=1.96 * s["se(coef)"], fmt="o",
                    color=CORES[stage], capsize=4, markersize=6, linewidth=1.5)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_yticks(y)
        ax.set_yticklabels([i.replace("_JAN", "") for i in s.index])
        _estilo(ax, ROTULOS[stage], "Coeficiente (log hazard ratio)")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Coeficientes do Cox com IC 95% — ajuste no treino (2011–2017)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_coeficientes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_validacao(res: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    for stage, r in res.items():
        d = r["auc_ano"].dropna(subset=["AUC"])
        ax.plot(d["EXERCICIO"], d["AUC"], marker="o", color=CORES[stage],
                linewidth=2, label=ROTULOS[stage])
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_ylim(0.45, 1.02)
    _estilo(ax, "AUC por exercício de teste", "Exercício", "AUC")
    ax.legend(fontsize=8)

    ax = axes[1]
    largura, x = 0.38, np.arange(len(FAIXAS))
    for i, (stage, r) in enumerate(res.items()):
        cal = r["calibracao"].set_index("FAIXA").reindex(FAIXAS)
        taxa = cal["EVENTOS"] / cal["N"]
        ax.bar(x + (i - 0.5) * largura, taxa.fillna(0), largura,
               color=CORES[stage], alpha=0.85, label=ROTULOS[stage])
    ax.set_xticks(x)
    ax.set_xticklabels(FAIXAS)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    _estilo(ax, "Taxa de evento por faixa — teste 2018–2024", "", "Taxa observada")
    ax.legend(fontsize=8)

    fig.suptitle("Validação fora da amostra", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_validacao.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_antecipacao(scores: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for stage in ("STAGE_2", "STAGE_3"):
        d = scores[(scores.STAGE == stage) & scores.ANO_EVENTO.notna()].copy()
        d["ANOS_ANTES"] = d["ANO_EVENTO"] - d["EXERCICIO"]
        g = (
            d[d.ANOS_ANTES.between(0, 5)]
            .groupby("ANOS_ANTES")["SCORE_PCT"].agg(["mean", "sem", "size"])
        )
        ax.plot(g.index, g["mean"], marker="o", color=CORES[stage],
                linewidth=2, label=ROTULOS[stage])
        ax.fill_between(g.index, g["mean"] - 1.96 * g["sem"], g["mean"] + 1.96 * g["sem"],
                        color=CORES[stage], alpha=0.18)
    ax.axhline(50, color="gray", linestyle="--", linewidth=1, label="Mediana da base")
    ax.invert_xaxis()
    _estilo(ax, "Antecipação: score médio nos exercícios antes do evento",
            "Exercícios antes do evento", "Percentil do score")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_antecipacao.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_distribuicao(ranking: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.0))
    prop = (
        ranking.groupby(["EXERCICIO", "FAIXA"], observed=True).size()
        .unstack(fill_value=0).pipe(lambda d: d.div(d.sum(axis=1), axis=0))
        .reindex(columns=FAIXAS)
    )
    cores = ["#1D9E75", "#EF9F27", "#E24B4A", "#534AB7"]
    base = np.zeros(len(prop))
    for faixa, cor in zip(FAIXAS, cores):
        ax.bar(prop.index, prop[faixa], bottom=base, color=cor, label=faixa, width=0.75)
        base += prop[faixa].to_numpy()
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    _estilo(ax, "Distribuição das faixas de risco por exercício", "Exercício", "Proporção")
    ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_distribuicao_risco.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> dict:
    import modelo

    print("=" * 70)
    print("NB04 — SCORE, RANKING E TRAJETÓRIAS")
    print("=" * 70)

    painel = pd.read_parquet(MART_DIR / "painel_eventos.parquet")
    scores, _ = pontua(painel)
    ranking = monta_ranking(scores)
    traj = trajetorias(ranking)

    ranking.to_parquet(MART_DIR / "ranking.parquet", index=False)
    traj.to_parquet(MART_DIR / "trajetorias.parquet", index=False)

    print(f"\nRanking: {len(ranking):,} linhas empresa-exercício")
    print(f"Empresas em deterioração contínua (slope>0, R²>=0.5, p<0.05): {len(traj)}")
    if len(traj):
        print("\nTop 10 por inclinação:")
        cols = ["DENOM_CIA", "N_ANOS", "SLOPE", "R2", "P_VALOR", "SCORE_FINAL_ULTIMO"]
        print(traj.head(10)[cols].to_string(index=False, float_format=lambda x: f"{x:8.3f}"))

    ultimo = int(ranking.EXERCICIO.max())
    print(f"\nFaixa crítica no exercício {ultimo}:")
    crit = ranking[(ranking.EXERCICIO == ultimo) & (ranking.FAIXA == "Crítico")]
    print(f"  {len(crit)} empresas")
    print(crit.head(10)[["DENOM_CIA", "SCORE_FINAL"]].to_string(index=False,
                                                               float_format=lambda x: f"{x:6.1f}"))

    print("\nGerando figuras...")
    res = modelo.main()
    fig_kaplan_meier(painel)
    fig_coeficientes(res)
    fig_validacao(res)
    fig_antecipacao(scores)
    fig_distribuicao(ranking)
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {p.name}")

    return {"ranking": ranking, "trajetorias": traj, "scores": scores, "modelo": res}


if __name__ == "__main__":
    # Execução por script não tem display; em notebook o backend do Jupyter
    # é preservado para que as figuras apareçam inline.
    import matplotlib
    matplotlib.use("Agg")
    main()

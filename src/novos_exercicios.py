"""
Teste com exercícios que não existiam quando o modelo foi desenhado (2025 em diante).

    python src/novos_exercicios.py --atualizar   # relê o painel do lakehouse
    python src/novos_exercicios.py               # usa o painel já salvo

Regra fixada antes de ver o resultado: o teste principal é o modelo publicado, ajustado
até ANO_CORTE, sem nenhum reajuste. Winsorização, quartis e faixas também vêm do treino.
O reajuste até 2024 aparece só como comparação secundária.

Entrada : data/mart/painel_contabil_recente.parquet (gold.painel_risco, todos os exercícios)
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import ANO_CORTE, MART_DIR, ULTIMO_EXERCICIO
from eventos import constroi_indices, marca_estagios
from modelo import (COVARIAVEIS, ajusta, auc_bootstrap, baseline_persistencia, calibracao,
                    estratifica, ganho_auc_pareado, monta_person_period, testa_ph, winsoriza)

ARQUIVO = MART_DIR / "painel_contabil_recente.parquet"


def avalia(painel: pd.DataFrame, stage: str, corte: int) -> dict:
    pp = monta_person_period(painel, stage, verbose=False)
    treino = pp[pp.EXERCICIO <= corte].copy()
    novo = pp[pp.EXERCICIO > ULTIMO_EXERCICIO].copy()
    (treino, novo), _ = winsoriza(treino, novo)
    strata = estratifica(treino, novo, testa_ph(treino))
    cox = ajusta(treino, strata=strata)
    cols = COVARIAVEIS + (strata or [])
    score_tr = cox.predict_partial_hazard(treino[cols]).to_numpy()
    score = cox.predict_partial_hazard(novo[cols]).to_numpy()

    base = baseline_persistencia(treino, novo)
    m = base["linhas_teste"]
    cal = calibracao(novo, score, np.quantile(score_tr, [0.33, 0.66, 0.90]))
    return {
        "cox": cox, "linhas": len(novo), "eventos": int(novo.EVENT.sum()),
        "auc": roc_auc_score(novo.EVENT, score),
        "ic": auc_bootstrap(novo.EVENT.to_numpy(), score)[1:],
        "auc_base": roc_auc_score(base["y_teste"], base["score_teste"]),
        "ic_base": auc_bootstrap(base["y_teste"], base["score_teste"])[1:],
        "ganho": ganho_auc_pareado(novo[m], score[m], base["score_teste"]),
        "calibracao": cal,
    }


def main(atualizar: bool = False) -> dict:
    if atualizar:
        from lakehouse import carrega_painel
        carrega_painel().to_parquet(ARQUIVO, index=False)
    contabil = pd.read_parquet(ARQUIVO)
    painel = marca_estagios(constroi_indices(contabil), verbose=False)

    res = {}
    for corte, rotulo in ((ANO_CORTE, "principal: modelo publicado"),
                          (ULTIMO_EXERCICIO, "secundário: reajustado")):
        for stage in ("STAGE_2", "STAGE_3"):
            r = res[(corte, stage)] = avalia(painel, stage, corte)
            g = r["ganho"]
            print(f"\n{stage} — {rotulo}, treino até {corte}")
            print(f"  linhas em risco: {r['linhas']} | eventos: {r['eventos']}")
            print(f"  Cox          AUC {r['auc']:.3f}  [{r['ic'][0]:.3f} – {r['ic'][1]:.3f}]")
            print(f"  Persistência AUC {r['auc_base']:.3f}  "
                  f"[{r['ic_base'][0]:.3f} – {r['ic_base'][1]:.3f}]")
            print(f"  Diferença pareada {g['dif']:+.3f}  [{g['ic'][0]:+.3f} – {g['ic'][1]:+.3f}]")
            print("  " + r["calibracao"].to_string(index=False).replace("\n", "\n  "))
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--atualizar", action="store_true", help="relê o painel do lakehouse")
    main(parser.parse_args().atualizar)

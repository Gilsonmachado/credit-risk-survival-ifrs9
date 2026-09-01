# Risco de Distress Financeiro e Default — Análise de Sobrevivência sobre Dados da CVM

Modelo de sobrevivência em tempo discreto para estimar **quando** uma companhia
aberta brasileira entra em distress financeiro ou insolvência estrutural, a partir
das Demonstrações Financeiras Padronizadas (DFP) da CVM, exercícios de 2009 a 2024.

A estrutura em dois estágios espelha o framework **IFRS 9** — o mesmo modelo
conceitual usado por bancos e seguradoras para classificar ativos e constituir
provisão. O diferencial em relação a um classificador de default é modelar a
**trajetória de deterioração**, não apenas o estado corrente.

---

## Resultados

Validação com corte temporal estrito: modelo ajustado em **2011–2017**, avaliado em
**2018–2024**. A métrica é o AUC da pergunta operacional — *dado o que se sabia até
o exercício anterior, a empresa entra no estágio neste exercício?*

### Stage 2 — Distress financeiro recuperável

| Modelo | AUC treino | AUC teste | IC 95% do teste |
|---|---|---|---|
| **Cox, processo de contagem** | 0,952 | **0,934** | [0,913 – 0,953] |
| Logística em tempo discreto | 0,923 | 0,868 | [0,821 – 0,905] |
| Persistência contábil (2 indicadores em t−1) | 0,913 | 0,902 | [0,855 – 0,943] |
| PL negativo em t−1, isolado | — | 0,750 | — |

### Stage 3 — Insolvência estrutural

| Modelo | AUC treino | AUC teste | IC 95% do teste |
|---|---|---|---|
| **Cox, processo de contagem** | 0,973 | **0,972** | [0,956 – 0,987] |
| Logística em tempo discreto | 0,972 | 0,969 | [0,951 – 0,986] |
| Persistência contábil (2 indicadores em t−1) | 0,946 | 0,929 | [0,908 – 0,950] |
| PL negativo em t−1, isolado | — | 0,672 | — |

### Leitura honesta desses números

O AUC alto **não** é mérito exclusivo do modelo. O evento é definido sobre as mesmas
contas que alimentam as covariáveis, e um balanço deteriorado em t−1 tende a seguir
deteriorado em t. Por isso a tabela inclui a **linha de base de persistência**: dois
indicadores binários do exercício anterior, sem nenhuma informação contínua.

O que os intervalos de confiança sustentam:

- **Stage 2** — o Cox supera a logística em tempo discreto com ICs separados
  (+0,066). Sobre a persistência o ganho é de +0,032, com **ICs sobrepostos**:
  não é estatisticamente significativo.
- **Stage 3** — Cox e logística em tempo discreto **empatam** (+0,004, ICs
  sobrepostos). Ambos superam a persistência com ICs separados (+0,044).

Ou seja: a modelagem de sobrevivência agrega valor mensurável sobre a heurística
ingênua no Stage 3, e no Stage 2 vence a logística mas não a persistência. Onde o
Cox realmente entrega é no que o AUC não mede — a estimativa de tempo até o evento,
a curva de antecipação e o ranqueamento contínuo.

### Calibração no período de teste

Faixas definidas pelos cortes do treino; cada empresa sai do conjunto de risco no
primeiro evento, então nenhuma observação pós-evento entra na tabela.

| Faixa | Stage 2 — n / eventos / taxa | Stage 3 — n / eventos / taxa |
|---|---|---|
| Baixo | 683 / 0 / 0,0% | 789 / 0 / 0,0% |
| Moderado | 795 / 0 / 0,0% | 750 / 0 / 0,0% |
| Alto | 614 / 9 / 1,5% | 575 / 3 / 0,5% |
| **Crítico** | 253 / 25 / **9,9%** | 207 / 22 / **10,6%** |

O AUC por exercício de teste fica entre 0,88 e 0,99 nos dois estágios, inclusive
atravessando 2020 — não há degradação por deriva temporal.

### Validação de face

As dez empresas com maior inclinação de deterioração contínua (critério: inclinação
positiva, R² ≥ 0,5 e p < 0,05 na regressão do score sobre o exercício) incluem
`MASSA FALIDA DA BRASIL PHARMA`, `OI S.A. — EM RECUPERAÇÃO JUDICIAL`,
`PDG REALTY`, `VIVER INCORPORADORA`, `NEXPE PARTICIPAÇÕES` e
`BROOKFIELD INCORPORAÇÕES`. São casos públicos e verificáveis de distress
corporativo brasileiro, identificados pelo modelo sem nenhuma informação além do
balanço.

A faixa crítica do exercício de 2024 tem 38 empresas, com `AMMO VAREJO`,
`SEQUOIA LOGÍSTICA`, `MARISA LOJAS`, `CVC BRASIL` e `MADERO` no topo.

---

## Definição do evento

| Estágio | Critério | Interpretação |
|---|---|---|
| **Stage 2** | PL < 0 **E** (prejuízo em 2 exercícios consecutivos **OU** PL/Ativo < 5% em 2 exercícios consecutivos) | Fragilidade persistente, com potencial de reversão |
| **Stage 3** | PL < 0 **E** prejuízo em 3 exercícios consecutivos **E** PL/Ativo < −10% | Insolvência estrutural |

Stage 3 prevalece sobre Stage 2.

### O critério é bom? O teste de reversibilidade

A pergunta que valida qualquer definição de evento é se as empresas que **saem** do
estágio realmente se recuperam. A resposta separa dois tipos de saída:

- **reversão real** — sai do estágio e não entra em nenhum outro;
- **reversão aparente** — sai do estágio e migra imediatamente para o outro; o
  critério mudou, a situação financeira não.

| Estágio | n | Reversão real | Reversão aparente | Permanece |
|---|---|---|---|---|
| Stage 2 | 233 | 12,4% | 21,9% | 65,7% |
| Stage 3 | 248 | **6,0%** | 18,1% | 75,8% |

Reversão real de 6,0% no Stage 3 — abaixo do limite de 10% adotado para eventos de
insolvência estrutural. É essa medida, e não a taxa bruta de saída, que sustenta o
Stage 3 como proxy de default.

---

## Arquitetura

Cada etapa consome o parquet da anterior. A lógica vive em `src/`; os notebooks são
a narrativa e importam essas funções, de modo que não existe código duplicado entre
o que roda e o que se lê.

| Notebook | Módulo | Etapa | Saída |
|---|---|---|---|
| `nb00_ingestao_cvm` | `ingestao.py` | Leitura das DFP, exercício por `DT_FIM_EXERC`, normalização de escala, identidade contábil | `painel_contabil.parquet` |
| `nb01_exploracao_painel` | — | Cobertura, materialidade, distribuição dos índices | — |
| `nb02_definicao_evento` | `eventos.py` | Estágios IFRS 9, janelas cientes de lacuna, reversibilidade | `painel_eventos.parquet` |
| `nb03_modelo_cox` | `modelo.py` | Processo de contagem, Cox variante no tempo, premissa de proporcionalidade | `person_period.parquet`, `coeficientes.parquet` |
| `nb04_validacao_temporal` | `modelo.py` | Corte 2017, benchmarks, bootstrap, calibração | — |
| `nb05_scoring_ranking` | `scoring.py` | Score combinado, faixas, antecipação, trajetórias | `ranking.parquet`, `trajetorias.parquet` |

```
CSVs da CVM (BPA, BPP, DRA · 2010–2024)
   └─ nb00 ─→ painel_contabil.parquet        6.595 empresa-exercício, 2009–2024
              └─ nb02 ─→ painel_eventos.parquet      6.332 linhas, 716 empresas
                         ├─ nb03/nb04 ─→ person_period.parquet   4.473 linhas em risco
                         └─ nb05 ─────→ ranking.parquet, trajetorias.parquet
```

---

## Covariáveis

Todas calculadas sobre a janela **[t−3, t−1]**, estritamente anterior ao exercício
avaliado, exigindo ao menos 2 exercícios presentes na janela.

| Covariável | Definição | Stage 2 | Stage 3 |
|---|---|---|---|
| `PL_RATIO_JAN` | Patrimônio Líquido / Ativo Total, média da janela | −0,963 (p<0,001) | −1,025 (p<0,001) |
| `ROA_JAN` | Lucro Líquido / Ativo Total, média da janela | −0,682 (p=0,171) | −3,470 (p<0,001) |
| `PREJUIZO_FREQ_JAN` | Frequência de exercícios com prejuízo na janela | +0,375 (p=0,032) | +0,812 (p<0,001) |

Coeficientes em log hazard ratio, ajuste no treino. Os sinais são os esperados:
mais patrimônio e mais rentabilidade reduzem o risco, prejuízo recorrente aumenta.

`ROA_JAN` **não é significativo no Stage 2** (p = 0,171). Isso está reportado
porque é informativo: para distress recuperável, a estrutura de capital discrimina
e a rentabilidade não; para insolvência estrutural, a rentabilidade passa a ser a
covariável de maior efeito.

---

## Como executar

```bash
pip install -r requirements.txt
```

Os CSVs da CVM não são versionados — são 2,1 GB de dado público. Baixe as DFP de
companhias abertas em [dados.cvm.gov.br](https://dados.cvm.gov.br/dataset/cia_aberta-doc-dfp)
mantendo a estrutura `dfp_cia_aberta_<ANO>/dfp_cia_aberta_<TIPO>_con_<ANO>.csv` e
aponte o caminho:

```bash
export CVM_RAW_DIR="/caminho/para/as/pastas"
```

O pipeline roda em sequência a partir de `src/`:

```bash
python ingestao.py && python eventos.py && python modelo.py && python scoring.py
```

Os parquets de `data/mart/` estão versionados (1,4 MB), então as etapas de `nb02`
em diante rodam sem precisar dos CSVs originais.

---

## Fonte dos dados

Demonstrações Financeiras Padronizadas (DFP) da Comissão de Valores Mobiliários,
companhias abertas listadas na B3, exercícios de 2009 a 2024. Contas utilizadas:
Ativo Total (`CD_CONTA = 1`, BPA), Patrimônio Líquido Consolidado (BPP) e Lucro
Líquido Consolidado (`CD_CONTA = 4.01`, DRA). O passivo é obtido por diferença,
porque o código da conta `2` é ambíguo entre exercícios na base da CVM.

## Stack

`pandas` · `pyarrow` · `lifelines` (`CoxTimeVaryingFitter`, `KaplanMeierFitter`) ·
`scikit-learn` (logística em tempo discreto, AUC) · `scipy` (regressão das
trajetórias) · `matplotlib`

---

## Limitações

Declaradas porque afetam a leitura dos resultados:

1. **O evento é contábil, não jurídico.** Stage 3 é proxy de insolvência estrutural
   construído sobre balanço, não recuperação judicial homologada. O teste de
   reversibilidade mede a qualidade dessa proxy, mas não a substitui.
2. **AUC inflado por autocorrelação.** Covariáveis e evento vêm das mesmas contas.
   A linha de base de persistência quantifica quanto disso é inércia do estado
   contábil; leia os dois números juntos, nunca o AUC isolado.
3. **Premissa de proporcionalidade violada no Stage 3** para `ROA_JAN` (p = 0,017)
   e `PREJUIZO_FREQ_JAN` (p = 0,029). O modelo com interação tempo × covariável
   altera o AUC de teste em +0,002 — a violação não muda as conclusões, e o modelo
   parcimonioso foi mantido. Documentado, não contornado.
4. **`BPP_con` de 2019 e 2022 ausentes** no conjunto baixado. Recuperados via
   `PENÚLTIMO` dos arquivos de 2020 e 2023 — 575 e 514 registros. Se você baixar a
   base completa da CVM, esses exercícios vêm do próprio arquivo.
5. **Exercícios sociais não coincidentes.** Empresas com encerramento em março são
   atribuídas ao ano de `DT_FIM_EXERC`, prática padrão mas que introduz
   heterogeneidade de até nove meses na comparação entre empresas.
6. **Três covariáveis.** Sem endividamento de curto prazo, liquidez, cobertura de
   juros ou setor. É a extensão natural do trabalho.
7. **Sobrevivência da amostra.** Empresas que deixam de reportar saem do painel por
   censura à direita, sem distinguir fechamento de capital de encerramento de
   atividade.

## Histórico

A primeira versão deste projeto colapsava o painel em uma linha por empresa, com
covariáveis iguais à média dos três primeiros exercícios observados, e reportava
C-Index de 0,924 fora da amostra. Uma auditoria posterior identificou que o desenho
produzia vazamento temporal em três pontos, e o projeto foi reconstruído.
O registro completo do que foi encontrado e do que mudou está em
[`docs/auditoria-v1.md`](docs/auditoria-v1.md).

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
| **Cox, processo de contagem** | 0,936 | **0,925** | [0,897 – 0,948] |
| Logística em tempo discreto | 0,912 | 0,881 | [0,837 – 0,917] |
| Persistência contábil (2 indicadores em t−1) | 0,921 | 0,910 | [0,866 – 0,945] |
| PL negativo em t−1, isolado | — | 0,779 | — |

### Stage 3 — Insolvência estrutural

| Modelo | AUC treino | AUC teste | IC 95% do teste |
|---|---|---|---|
| **Cox, processo de contagem** | 0,970 | **0,971** | [0,952 – 0,984] |
| Logística em tempo discreto | 0,967 | 0,957 | [0,936 – 0,975] |
| Persistência contábil (2 indicadores em t−1) | 0,936 | 0,932 | [0,908 – 0,953] |
| PL negativo em t−1, isolado | — | 0,696 | — |

### Leitura honesta desses números

O AUC alto **não** é mérito exclusivo do modelo. O evento é definido sobre as mesmas
contas que alimentam as covariáveis, e um balanço deteriorado em t−1 tende a seguir
deteriorado em t. Por isso a tabela inclui a **linha de base de persistência**: dois
indicadores binários do exercício anterior, sem nenhuma informação contínua.

A comparação entre modelos é pareada: as mesmas linhas de teste, com IC 95% da
**diferença** de AUC, reamostrando empresas (2.000 reamostras).

| Diferença de AUC no teste | Stage 2 | Stage 3 |
|---|---|---|
| Cox − persistência | +0,015 [−0,025; +0,063] | **+0,039 [+0,017; +0,060]** |
| Cox − logística | **+0,045 [+0,010; +0,082]** | **+0,014 [+0,004; +0,026]** |
| Logística − persistência | −0,030 [−0,081; +0,023] | **+0,025 [+0,003; +0,047]** |

Em negrito, as diferenças cujo intervalo não inclui zero.

- **Stage 2** — o Cox vence a logística, mas **não** há evidência de que vença a
  persistência. Para distress recuperável, dois indicadores simples do ano anterior
  discriminam quase tão bem quanto o modelo.
- **Stage 3** — o Cox vence a persistência e, por margem pequena, a logística.

São 39 eventos de teste no Stage 2 e 27 no Stage 3, o que explica a largura dos
intervalos. Onde o Cox entrega o que os outros não entregam é no que o AUC não mede:
a estimativa de tempo até o evento, a curva de antecipação e o ranqueamento contínuo.

### Calibração no período de teste

Faixas definidas pelos cortes do treino; cada empresa sai do conjunto de risco no
primeiro evento, então nenhuma observação pós-evento entra na tabela.

| Faixa | Stage 2 — n / eventos / taxa | Stage 3 — n / eventos / taxa |
|---|---|---|
| Baixo | 716 / 0 / 0,0% | 763 / 0 / 0,0% |
| Moderado | 902 / 0 / 0,0% | 841 / 0 / 0,0% |
| Alto | 583 / 13 / 2,2% | 593 / 3 / 0,5% |
| **Crítico** | 243 / 26 / **10,7%** | 209 / 24 / **11,5%** |

O AUC por exercício de teste fica entre 0,88 e 0,99 nos dois estágios, inclusive
atravessando 2020 — não há degradação por deriva temporal.

### Teste com exercícios novos (2025 em diante)

O modelo foi desenhado com dados até 2024. Este teste usa os exercícios que chegaram depois,
lidos do lakehouse, e o modelo publicado, ajustado até 2017, **sem nenhum reajuste**. A regra
foi fixada antes de ver o resultado.

| Estágio | Linhas em risco | Eventos | Cox | Persistência contábil | Diferença pareada |
|---|---|---|---|---|---|
| Stage 2 | 384 | 6 | 0,894 [0,826 – 0,971] | 0,935 [0,883 – 0,990] | −0,042 [−0,099; +0,008] |
| Stage 3 | 386 | 6 | **0,978** [0,953 – 0,994] | 0,943 [0,890 – 0,995] | +0,035 [−0,008; +0,083] |

No Stage 3, os 6 eventos caíram na faixa crítica, que tem 31 das 386 linhas. No Stage 2, o
Cox ficou abaixo da linha de base, o que reforça que ali ele não acrescenta discriminação.

**São só 6 eventos por estágio**, e nenhuma das diferenças é significativa: o teste é
compatível com o resultado de 2018–2024, mas não o confirma sozinho. Além disso, 2026 tem
apenas 10 linhas, de companhias que já encerraram o exercício, e 37 companhias com dados de
2024 ainda não aparecem em 2025. Reproduz com `python src/novos_exercicios.py`.

### Validação de face

As dez empresas com maior inclinação de deterioração contínua (critério: inclinação
positiva, R² ≥ 0,5 e p < 0,05 na regressão do score sobre o exercício) incluem
`PDG REALTY`, `VIVER INCORPORADORA`, `NEXPE PARTICIPAÇÕES` e
`BROOKFIELD INCORPORAÇÕES`. São casos públicos e verificáveis de distress
corporativo brasileiro, identificados pelo modelo sem nenhuma informação além do
balanço.

A faixa crítica do exercício de 2024 tem 38 empresas, com `AMMO VAREJO`,
`SEQUOIA LOGÍSTICA`, `MARISA LOJAS` e `CVC BRASIL` no topo. É um ranking relativo de
risco contábil, não uma previsão de falência de nenhuma delas.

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
| Stage 2 | 229 | 14,0% | 23,1% | 62,9% |
| Stage 3 | 263 | **5,7%** | 17,1% | 77,2% |

Reversão real de 5,7% no Stage 3 — abaixo do limite de 10% adotado para eventos de
insolvência estrutural. É essa medida, e não a taxa bruta de saída, que sustenta o
Stage 3 como proxy de default.

---

## Arquitetura

Cada etapa consome o parquet da anterior. A lógica vive em `src/`; os notebooks são
a narrativa e importam essas funções, de modo que não existe código duplicado entre
o que roda e o que se lê.

| Notebook | Módulo | Etapa | Saída |
|---|---|---|---|
| `nb00_ingestao_cvm` | `ingestao.py` | Leitura das DFP, exercício por `DT_FIM_EXERC`, normalização de escala, descarte de valores em conflito | `painel_contabil.parquet` |
| `nb01_exploracao_painel` | — | Cobertura, materialidade, distribuição dos índices | — |
| `nb02_definicao_evento` | `eventos.py` | Estágios IFRS 9, janelas cientes de lacuna, reversibilidade | `painel_eventos.parquet` |
| `nb03_modelo_cox` | `modelo.py` | Processo de contagem, Cox variante no tempo, premissa de proporcionalidade | `person_period.parquet`, `coeficientes.parquet` |
| `nb04_validacao_temporal` | `modelo.py` | Corte 2017, benchmarks, bootstrap, calibração | — |
| `nb05_scoring_ranking` | `scoring.py` | Score combinado, faixas, antecipação, trajetórias | `ranking.parquet`, `trajetorias.parquet` |

```
CSVs da CVM (BPA, BPP, DRE · 2010–2025)
   └─ nb00 ─→ painel_contabil.parquet        6.609 empresa-exercício, 2009–2024
              └─ nb02 ─→ painel_eventos.parquet      6.443 linhas, 725 empresas
                         ├─ nb03/nb04 ─→ person_period.parquet   4.592 linhas em risco no Stage 2, 4.520 no Stage 3
                         └─ nb05 ─────→ ranking.parquet, trajetorias.parquet
```

---

## Covariáveis

Todas calculadas sobre a janela **[t−3, t−1]**, estritamente anterior ao exercício
avaliado, exigindo ao menos 2 exercícios presentes na janela.

| Covariável | Definição | Stage 2 | Stage 3 |
|---|---|---|---|
| `PL_RATIO_JAN` | Patrimônio Líquido / Ativo Total, média da janela | −0,626 (p<0,001) | −1,094 (p<0,001) |
| `ROA_JAN` | Lucro Líquido / Ativo Total, média da janela | −0,554 (p=0,196) | −2,811 (p<0,001) |
| `PREJUIZO_FREQ_JAN` | Frequência de exercícios com prejuízo na janela | +0,468 (p=0,005) | +0,763 (p<0,001) |

Coeficientes em log hazard ratio, ajuste no treino. Os sinais são os esperados:
mais patrimônio e mais rentabilidade reduzem o risco, prejuízo recorrente aumenta.

`ROA_JAN` **não é significativo no Stage 2** (p = 0,196). Isso está reportado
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

Quem tem acesso ao [Lakehouse CVM](https://github.com/Gilsonmachado/cvm-lakehouse-databricks)
pode trocar a primeira etapa pela leitura direta de `gold.painel_risco`:

```bash
pip install -r ../requirements-lakehouse.txt
databricks auth login --host https://<seu-workspace>.azuredatabricks.net
export DATABRICKS_HOST=https://<seu-workspace>.azuredatabricks.net
python ingestao.py --fonte lakehouse
```

As duas fontes geram o mesmo painel, linha a linha, até o exercício de 2024.

Os parquets de `data/mart/` estão versionados (1,5 MB), então as etapas de `nb02`
em diante rodam sem precisar dos CSVs originais.

---

## Fonte dos dados

Demonstrações Financeiras Padronizadas (DFP) da Comissão de Valores Mobiliários,
companhias abertas listadas na B3, exercícios de 2009 a 2024. Contas utilizadas:
Ativo Total (`CD_CONTA = 1`, BPA), Patrimônio Líquido Consolidado (BPP) e Lucro
Líquido Consolidado (DRE, pela descrição da conta). O passivo é obtido por diferença,
porque o código da conta `2` é ambíguo entre exercícios na base da CVM.

O mesmo painel é produzido pelo [Lakehouse CVM no Azure Databricks](https://github.com/Gilsonmachado/cvm-lakehouse-databricks),
que automatiza a ingestão. Foi ao comparar os dois que apareceram os defeitos abaixo.

## Correções (dezembro de 2026)

A primeira versão lia o lucro da linha 4.01 da DRA, que muitas companhias entregaram
zerada, sobretudo de 2009 a 2011: 407 exercícios com lucro zero, contra 107 na DRE.
Também faltava o patrimônio líquido de 121 exercícios, por arquivos ausentes. Com os
dados corrigidos:

- o AUC de teste do Cox foi de 0,934 para 0,925 no Stage 2 e de 0,972 para 0,971 no Stage 3;
- a comparação entre modelos passou a usar a diferença pareada, em vez da sobreposição de
  intervalos isolados;
- dois lucros que a CVM publica com valores contraditórios na mesma entrega são descartados.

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
3. **Premissa de proporcionalidade violada no Stage 3** para `PREJUIZO_FREQ_JAN`
   (p = 0,022). O modelo com interação tempo × covariável altera o AUC de teste em menos
   de 0,001 — a violação não muda as conclusões, e o modelo parcimonioso foi mantido.
   Documentado, não contornado.
4. **Poucos eventos no teste.** São 39 no Stage 2 e 27 no Stage 3. Diferenças pequenas
   entre modelos não são detectáveis com essa amostra.
5. **Exercícios sociais não coincidentes.** Empresas com encerramento em março são
   atribuídas ao ano de `DT_FIM_EXERC`, prática padrão mas que introduz
   heterogeneidade de até nove meses na comparação entre empresas.
6. **Três covariáveis.** Sem endividamento de curto prazo, liquidez, cobertura de
   juros ou setor. É a extensão natural do trabalho.
7. **Sobrevivência da amostra.** Empresas que deixam de reportar saem do painel por
   censura à direita, sem distinguir fechamento de capital de encerramento de
   atividade.

## Licença

MIT — ver [LICENSE](LICENSE).

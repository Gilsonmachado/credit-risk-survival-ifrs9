# Auditoria da primeira versão e registro das correções

Documento de rastreabilidade. A primeira versão do projeto reportava C-Index de
0,924 fora da amostra no Stage 3 e concluía ausência de overfitting. A auditoria
mostrou que três defeitos de alinhamento temporal sustentavam esse número. Este
registro existe porque um modelo de risco precisa de trilha de decisão — e porque
o achado é mais instrutivo que o resultado.

---

## Defeito 1 — Painel deslocado um exercício

Cada arquivo anual da CVM traz **dois exercícios** por empresa na coluna
`ORDEM_EXERC`: `ÚLTIMO` (o ano de referência do arquivo) e `PENÚLTIMO` (o anterior,
reapresentado). A versão original atribuía o ano pelo **nome da pasta** e resolvia a
duplicidade com `pivot_table(..., aggfunc="first")`.

Como o `PENÚLTIMO` aparece primeiro no arquivo, o pivot escolhia sistematicamente o
exercício errado. Demonstração com o Banco do Brasil (`00.000.000/0001-91`):

| Arquivo | `ORDEM_EXERC` | `DT_FIM_EXERC` | `VL_CONTA` | Destino no mart original |
|---|---|---|---|---|
| 2015 | PENÚLTIMO | 2014-12-31 | 1.278.136.948 | **gravado como `ANO = 2015`** |
| 2015 | ÚLTIMO | 2015-12-31 | 1.388.864.529 | descartado |

Verificado em 2010, 2015, 2020 e 2024: o `PENÚLTIMO` vencia em **99,7%** dos casos
(367 de 372 em 2010; 467 de 467 em 2024).

**Efeito.** O painel rotulado 2010–2024 continha os exercícios 2009–2023. O
exercício de 2024 nunca entrava na análise. Coeficientes e C-Index não eram
invalidados por este defeito, porque covariáveis e evento deslizavam juntos — mas
toda afirmação de data na documentação estava errada em um ano, e as ~10 empresas em
que o `ÚLTIMO` venceu ficavam desalinhadas do resto do painel.

**Correção.** O exercício passa a vir de `DT_FIM_EXERC`. Os dois `ORDEM_EXERC` são
lidos e a deduplicação prefere o `ÚLTIMO`, caindo para o `PENÚLTIMO` só quando o
arquivo do próprio exercício não existe. Isso recuperou de bônus os exercícios de
2019 e 2022 do BPP, cujos arquivos faltavam no conjunto baixado — 575 e 514
registros.

---

## Defeito 2 — Covariável invadindo o evento

O NB03 original construía as covariáveis como a média dos **três primeiros
exercícios** de cada empresa:

```python
df_base = df.groupby("CNPJ_CIA").apply(lambda g: g.nsmallest(3, "ANO"))
```

E o tempo até o evento era `ano_evento − ano_inicio`. O comentário no código dizia
*"captura o perfil financeiro antes do evento, não depois"*, o que só é verdade
quando `T ≥ 3`.

| Estágio | Empresas com evento | Com `T < 3` | Proporção |
|---|---|---|---|
| Stage 2 | 88 | **47** | **53,4%** |
| Stage 3 | 68 | 12 | 17,6% |

No Stage 2, **42 empresas tinham `T = 1`** — o evento ocorria no segundo exercício
observado, e a janela de covariáveis cobria o ano do evento e os dois seguintes.

O agravante: `PL_RATIO`, `ROA` e `PREJUIZO` são exatamente as variáveis que
**definem** o evento. Para mais da metade dos eventos do Stage 2, a covariável
continha a resposta. Isso também explica o resultado que a documentação original
tratava como curiosidade — a logística superar o Cox no Stage 2 por 1,8 p.p.: os
dois modelos viam o mesmo vazamento, e a logística está estruturalmente mais
próxima da definição do evento.

**Correção.** Formato de processo de contagem. Uma linha por empresa-exercício em
risco, covariáveis agregadas sobre `[t−3, t−1]`, evento em `t`, e a empresa deixa o
conjunto de risco no primeiro evento. A janela termina em `t−1` por construção.

---

## Defeito 3 — O corte temporal não era temporal

No NB05 original:

```python
surv_treino = df_treino.groupby("CNPJ_CIA").agg(
    T_STAGE2=("T_STAGE2", "first"), E_STAGE2=("E_STAGE2", "first"), ...)
```

`T` e `E` **não eram recalculados** para a janela de treino. Vinham do
`dataset_com_eventos.parquet`, onde o NB02 os havia calculado sobre o painel
completo. Os rótulos de treino carregavam eventos do período de teste.

| Estágio | Rótulos de evento no treino | Evento ocorreu após 2018 | Eventos reais até 2018 |
|---|---|---|---|
| Stage 2 | 80 | **19 (23,8%)** | 61 |
| Stage 3 | 65 | **19 (29,2%)** | 46 |

Quase um terço dos eventos de default usados para ajustar o modelo só ocorria dentro
do período de teste.

Havia um segundo vazamento, no lado da avaliação. O C-Index fora da amostra usava
como preditor a **média do score ao longo de todo o período de teste**:

```python
scores_empresa = df_oos.groupby("CNPJ_CIA").agg(SCORE_S3=("SCORE_S3", "mean"))
```

Das 376 observações das 70 empresas com evento no teste, **250 (66,5%)** eram de
exercícios posteriores ao evento — quando os índices já estão arrasados:

| | `SCORE_S3` médio |
|---|---|
| Até o exercício do evento | 8,42 |
| Após o evento | **13,76** (+63%) |

**Efeito.** O C-Index de 0,924 não media antecipação; media em boa parte a descrição
do estado pós-evento. A subida de 0,822 para 0,924 do treino para o teste era
atribuída na documentação à crise de 2020 — a explicação está nas duas linhas de
código acima. A mesma contaminação inflava a tabela de calibração, cuja faixa
crítica era alimentada pelos anos posteriores ao default.

**Correção.** No formato de processo de contagem o corte temporal é uma filtragem
por exercício: eventos posteriores ao corte simplesmente não existem nas linhas de
treino, ficando corretamente censurados. E como cada empresa sai do conjunto de
risco no primeiro evento, não há linha pós-evento para contaminar a avaliação.

---

## Divergências entre documentação e código

| Afirmação na documentação original | O que o código fazia |
|---|---|
| "525 empresas analisadas" | 525 era o número de empresas **no teste**; a base survival tinha 651 e o painel 711 |
| "Teste log-rank por covariável (\*\*\* p<0,01)" | `PREJUIZO_FREQ` retornava **NaN** — mediana zero, um dos grupos sem eventos. Não era testável |
| "Schoenfeld indicou violação para PL_RATIO → estratificação" | A estratificação era aplicada **antes** do teste; o ajuste sem estratos nunca aparecia. Justificativa não reproduzível |
| "Ganho Cox vs logística: +8,2 p.p." | O próprio notebook imprimia *"ICs sobrepostos — diferença não significativa"*. A documentação omitia |
| "Winsorização calculada exclusivamente no treino" | Verdade para as covariáveis agregadas; **falso** para `PL_RATIO` e `ROA` na linha, que usavam quantis do painel inteiro |
| "ALAV_RATIO removido por variância zero" | `ALAV_RATIO` não existia em nenhum ponto do projeto |
| — | NB00 células 8 a 12 calculavam ROE, alavancagem, margem e `DEFAULT_t1` **depois** do `to_parquet`. Código morto |
| — | `ESCALA_MOEDA` (MIL / UNIDADE) ignorada. Consistente por empresa, então os índices estavam protegidos, mas valores absolutos não eram comparáveis |

Sobre a premissa de proporcionalidade: no dado corrigido e com teste explícito por
interação com log do tempo, `PL_RATIO_JAN` **não** viola a premissa em nenhum dos
estágios (p = 0,31 e p = 0,09). Quem viola são `ROA_JAN` e `PREJUIZO_FREQ_JAN`, no
Stage 3. A decisão original de estratificar `PL_RATIO` não se sustenta no dado
corrigido.

---

## Melhorias além das correções

1. **Filtro de materialidade.** Holdings pré-operacionais aparecem na DFP com
   balanço nominal — `JBS N.V.` reportou Ativo Total de **R$ 67** no exercício de
   2022, antes da reorganização societária, e o modelo a classificava na faixa
   crítica. Piso de R$ 1 milhão em ativo e exigência de passivo positivo. A empresa
   mediana do painel tem R$ 2,6 bilhões; o corte atinge 4% das linhas e remove o
   artefato.

2. **Razão social no painel.** A versão original trabalhava só com CNPJ, o que
   impedia qualquer validação de face. Com `DENOM_CIA`, as trajetórias de
   deterioração passam a ser verificáveis: `MASSA FALIDA DA BRASIL PHARMA`,
   `OI — EM RECUPERAÇÃO JUDICIAL`, `PDG REALTY`, `VIVER INCORPORADORA`.

3. **Janelas cientes de lacuna.** As janelas de prejuízo usavam `.rolling(k)`, que é
   posicional: uma empresa sem reporte em 2015 tinha 2014 e 2016 tratados como
   consecutivos. A defasagem passa a ser por exercício.

4. **Linha de base de persistência.** Dois indicadores binários de `t−1`, sem
   informação contínua. Sem essa comparação, um AUC de 0,97 é lido como poder
   preditivo quando parte é inércia do estado contábil. É a métrica que faltava
   para interpretar o resultado.

5. **Benchmark comparável.** A logística original era ajustada e avaliada na mesma
   amostra, sem divisão. Agora é uma logística em tempo discreto sobre as mesmas
   linhas do processo de contagem, ajustada no treino e avaliada no teste.

6. **Normalização de escala e identidade contábil.** `ESCALA_MOEDA` convertida para
   unidades; a identidade `ATIVO = PASSIVO + PL` fecha com erro máximo zero.

---

## O que sobreviveu à auditoria

Registrado com a mesma clareza dos defeitos.

O **diagnóstico de reversibilidade** do NB02 é a melhor parte do projeto original:
a distinção entre reversão real e aparente é uma construção própria, corretamente
implementada, e **replica no dado corrigido** — 6,0% de reversão real no Stage 3
contra 6,4% originais, mesma conclusão. A hierarquia Stage 2 / Stage 3 mapeada no
IFRS 9, os sinais econômicos dos coeficientes, a penalização L2 justificada pela
correlação entre covariáveis, o bootstrap com semente fixa e a decisão de imprimir
o aviso de ICs sobrepostos permaneceram inteiros.

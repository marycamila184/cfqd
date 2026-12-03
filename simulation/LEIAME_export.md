# CFQD: simulações (as cinco geometrias do PDF "Bases simuladas com ótimos locais")

Esta pasta tem tudo o que foi usado e produzido nas simulações: as bases, a divisão treino/teste,
os modelos treinados, os contrafactuais de todos os métodos, as métricas e algumas figuras.

**A pergunta:** onde a busca local do DiCE tende a ficar presa em ótimos locais, a seleção por
Quality-Diversity (QD) se sai melhor que a do DiCE?

**O que rodou:** a mesma grade do experimento principal, com 4 modelos × 12 métodos × 10 seeds ×
5 orçamentos × 20 pontos explicados, em 5 bases. São 2.400 configurações, todas sem falha. Os três
primeiros modelos são os do experimento principal. O quarto, `nn_tuned`, só existe aqui (ver
"modelos/").

Gerado por `simulation/export.py` no repositório `cfqd` (pasta `simulation/`), em 2026-12-02.

## Conteúdo

```text
README.md            este arquivo
figuras/             4 PNGs para olhar primeiro                                       3 MB
bases/               os dados, a configuração e o treino/teste de cada seed             3 MB
modelos/             os modelos treinados (5 bases × 10 seeds × 4 modelos) e as        51 MB
                     predições de cada modelo em cada linha das bases
grades/              predições numa grade regular, para desenhar as fronteiras         57 MB
contrafactuais/      os contrafactuais de todos os métodos (cerca de 6,9 milhões)       95 MB
resultados/          as métricas: as mesmas do experimento principal e as do ótimo     56 MB
                     global
codigo/              o pacote Python e um script para abrir os modelos                 0,3 MB
```

Tudo é CSV, Parquet, JSON ou PNG. No R, os Parquet abrem com `arrow::read_parquet()`.

## Por onde começar

1. **`figuras/`**: os resultados em imagem (descritos abaixo).
2. **`resultados/oracle_summary.csv`**: por base, modelo, método e orçamento, se o método achou o
   contrafactual mais próximo possível (o ótimo global).
3. **`resultados/table.csv`**: as métricas do experimento principal (distância, diversidade,
   cobertura, plausibilidade...), no mesmo formato da exportação anterior.
4. **Para o painel:** `grades/` (as fronteiras) e `contrafactuais/` (os pontos).

## figuras/

| Arquivo | O que mostra |
| --- | --- |
| `boundary_nn_tuned_seed0.png` | as 5 bases (linhas) × 8 métodos (colunas): a região favorável do modelo `nn_tuned` (azul claro), um ponto explicado (X), o ótimo global dele (estrela) e os 10 contrafactuais que cada método devolve (regra A). Embaixo de cada quadro: quantos dos 10 são pontos de fato diferentes |
| `boundary_rf_seed0.png` | o mesmo para a Random Forest |
| `budget.png` | média das 5 bases: a % de pontos em que cada método achou o ótimo global e a diversidade dos 10, conforme o orçamento cresce (RF e `nn_tuned`) |
| `ns_rules.png` | NS e NSLC: o conjunto inteiro que eles devolvem (cerca de 200 pontos) e os 10 que cada regra (A, B, C) escolhe dele |

Nas molas (3D), as figuras abrem o cilindro: ângulo θ na horizontal e altura x3 na vertical, como
na figura 12 do PDF.

**Em resumo:**

- **O DiCE original** fica preso: acha o ótimo global em cerca de 4% dos pontos, e mais orçamento
  não ajuda, porque a parada antecipada encerra a busca.
- **O DiCE corrigido** acha o ótimo (95–99%), mas os 10 contrafactuais viram praticamente o mesmo
  ponto.
- **O MAP-Elites** acha quase tão bem (90–97%) e devolve pontos diferentes.
- **NS, surprise e novelty+surprise** são muito diversos, mas se afastam: acham o ótimo em menos
  da metade dos pontos.
- **A busca aleatória** é forte em 2D e 3D.

## bases/

| Arquivo | Conteúdo |
| --- | --- |
| `<base>.csv` | `linha` (o identificador da linha, usado em todos os outros arquivos), `x1`, `x2` (`x3` nas molas), `classe` (o rótulo original do PDF), `y` (1 = classe favorável) |
| `<base>_splits.csv` | `linha` e uma coluna por seed (`seed0` ... `seed9`) com `treino` ou `teste`: a divisão 70/30 estratificada que cada seed usou |
| `<base>.yaml` | as variáveis: todas numéricas, livres e cada uma no próprio grupo |
| `<base>_meta.json` | semente de geração (123), md5 dos dados, contagem por classe, qual classe é a favorável |

| Base | Caso do PDF | Linhas | Variáveis | Classe favorável (y = 1) | Pontos explicados |
| --- | --- | --- | --- | --- | --- |
| `sim_gauss_vale` | 1. gaussianas com vale | 1.500 | x1, x2 | A (as duas normais laterais) | de B, no vale |
| `sim_gauss_acima` | 2. gaussianas com B acima | 3.000 | x1, x2 | A (as duas normais de baixo) | de B, acima |
| `sim_senoides` | 3. senoides cruzadas | 2.000 | x1, x2 | 1 | da classe 2 |
| `sim_espirais` | 4. espirais entrelaçadas | 10.000 | x1, x2 | 1 | da classe 2 |
| `sim_molas` | 5. molas 3D | 10.000 | x1, x2, x3 | 1 | da classe 2 |

- **Gaussianas:** a classe favorável é a A porque o caso interessante do PDF é o de um ponto de B.
  A densidade de A tem dois modos; no caso 2, há dois contrafactuais empatados, um de cada lado.
- **Espirais:** seguem o código do `mlbench.spirals`, com raio (2w + 1)/3 e ruído na direção
  normal à curva, não a fórmula simplificada do texto do PDF. Por isso batem com as figuras do PDF.
- **Molas:** reaproveitam a amostra das espirais, mantendo o ângulo, com raio 1 + N(0; 0,05²) e
  altura x3 = 6r.
- **Reprodutibilidade:** o sorteio do R não se reproduz em Python, então os pontos não são os
  mesmos do PDF. As bases de referência são estas.
- **Pontos explicados:** em cada seed, 20 pontos do teste que o modelo prediz na classe
  desfavorável.

## modelos/

```text
modelos/<base>/seed<k>/
  logreg_pt.pt          lr        regressão logística (PyTorch)
  trees.pkl             rf        Random Forest (scikit-learn)
  mlp.pt                nn        MLP 32-16 (PyTorch)
  mlp_tuned.pt          nn_tuned  MLP com a arquitetura escolhida no treino (PyTorch)
  metrics.json          acurácia e acurácia balanceada no treino e no teste, de cada modelo
  params.json           os hiperparâmetros de cada modelo
  tuning_nn_tuned.json  a busca do nn_tuned: as 8 combinações testadas e a escolhida
modelos/predicoes_<base>.parquet   linha, seed, modelo, prob_favoravel, pred
```

Todos os modelos usam pesos de classe balanceados. Cada seed tem o próprio treino, então cada seed
tem os próprios modelos.

- **`lr`, `rf` e `nn`** são os do experimento principal, sem mudança: `rf` com 100 árvores e
  `min_samples_leaf = 5`, `nn` com camadas 32-16 e early stopping.
- **Atenção:** a `lr` não representa nenhuma dessas geometrias (só mais ou menos o caso 2). A `nn`
  não aprende as espirais nem as molas, com acurácia perto de 50%. Nesses casos o modelo é quase
  uma reta e não há ótimo local.
- **`nn_tuned`:** uma MLP com arquitetura e taxa de aprendizado escolhidas usando só o treino de
  cada seed.
  - Candidatos: camadas 32-16, 64-64, 128-128-128 e 256-256-256, cada uma com taxa de aprendizado
    0,001 ou 0,003. Adam, lote de 128, até 600 épocas, early stopping com paciência 60.
  - Critério: acurácia balanceada em 20% do treino separados para validação (estratificado). Ganha
    a menor rede a até 0,01 da melhor, porque diferenças menores são ruído numa validação de
    poucas centenas de pontos.
  - A escolhida é retreinada no treino inteiro. O teste nunca entra na escolha.

**Acurácia balanceada no teste (média das 10 seeds):**

| Base | `lr` | `rf` | `nn` | `nn_tuned` |
| --- | --- | --- | --- | --- |
| gauss_vale | 0,54 | 0,91 | 0,92 | 0,91 |
| gauss_acima | 0,94 | 0,98 | 0,98 | 0,98 |
| senoides | 0,60 | 0,93 | 0,93 | 0,93 |
| espirais | 0,50 | 0,96 | 0,53 | **0,997** |
| molas | 0,49 | 0,98 | 0,55 | **0,994** |

**Para usar um modelo em pontos novos:** `codigo/prever.py` (ver "codigo/").

## grades/

Para desenhar a fronteira sem abrir os modelos.

- `grade_<base>.parquet`: os pontos da grade (`ponto`, `x1`, `x2` e, nas molas, `theta` e `x3`).
- `predicoes_grade_<base>.parquet`: `ponto`, `seed`, `modelo`, `prob_favoravel`.

**Bases 2D:** a grade tem 200 × 200 pontos e cobre a amplitude dos dados mais 10% de cada lado.

**Molas:** a grade é a superfície do cilindro (raio 1), com 240 ângulos (θ de −π a π) × 300
alturas, x1 = cos θ e x2 = sin θ. Dá para pintar a superfície em 3D, como na figura 11 do PDF, ou
abrir em θ × x3, como na figura 12.

```r
library(arrow); library(dplyr)
grade <- read_parquet("grades/grade_sim_espirais.parquet")
prob  <- read_parquet("grades/predicoes_grade_sim_espirais.parquet") |>
  filter(seed == 0, modelo == "nn_tuned") |> left_join(grade, by = "ponto")
```

## contrafactuais/

`contrafactuais/<base>.parquet` tem uma linha por contrafactual:

| Coluna | Significado |
| --- | --- |
| `model`, `seed`, `method`, `familia` | modelo, seed, método e família (`DiCE`, `QD` ou `controle`) |
| `instance_id` | o ponto explicado: é a `linha` dele em `bases/<base>.csv` |
| `budget` | orçamento de consultas ao modelo: 500, 1.000, 2.000, 5.000 ou 10.000 (buscas independentes) |
| `cf_id`, `found_at`, `n_queries`, `seconds` | número no conjunto, consulta em que foi achado, custo da busca |
| `x1`, `x2` (`x3`) | o contrafactual |
| `valido` | 1 se o modelo o prediz na classe favorável |
| `sel_A`, `sel_B`, `sel_C` | 1 se ele está entre os 10 que a regra escolhe |

**As três regras** escolhem 10 contrafactuais de cada método, para comparar métodos que devolvem
conjuntos de tamanhos diferentes:

- **A:** o mais próximo, depois um a um o mais distante dos já escolhidos (espalhados);
- **B:** os 10 mais próximos;
- **C:** os 10 de menor perda do DiCE (proximidade + número de variáveis alteradas).

Nas simulações B e C quase coincidem: com 2 ou 3 variáveis, quase todo contrafactual muda todas.

**O que foi exportado:**

- **Em todos os orçamentos:** os 10 de cada regra, de todos os métodos.
- **No orçamento de 10.000:** o conjunto inteiro dos métodos DiCE e QD. O MAP-Elites devolve um
  contrafactual por célula; as variantes de novelty devolvem o arquivo mais a população final.
- **Só os 10 de cada regra:** `dice_archive`, `dice_noselect` e `random`, que devolvem todo
  candidato válido (milhares por ponto).

| `method` | Família | O que é |
| --- | --- | --- |
| `dice_genetic` | DiCE | o algoritmo genético do `dice-ml` 0.12, como ele é |
| `dice_genetic_fixed` | DiCE | o mesmo, com os dois bugs corrigidos e sem parada antecipada (**a comparação principal**) |
| `dice_genetic_full`, `dice_genetic_fixed_early` | DiCE | ablação: só os bugs, só a parada antecipada |
| `dice_map_elites`, `dice_ns`, `dice_nslc`, `dice_surprise`, `dice_novelty_surprise` | QD | a seleção do GA trocada por QD |
| `dice_archive`, `dice_noselect`, `random` | controle | GA com memória, sem seleção, busca aleatória |

## resultados/

### As métricas do experimento principal (Guidotti 2024)

| Arquivo | Uma linha por |
| --- | --- |
| `by_seed.csv` | (base, modelo, método, seed, orçamento), com a média dos 20 pontos e uma coluna por métrica |
| `table.csv` | (base, modelo, método, orçamento, métrica, regra, k), com média e desvio padrão entre as 10 seeds (`mean`, `std`, `n_seeds`) |

**São as mesmas métricas do experimento principal (bases reais), com as mesmas colunas na mesma
ordem:** o mesmo código lê as tabelas dos dois experimentos. Só os métodos diferem: as ablações `dice_genetic_full` e
`dice_genetic_fixed_early` só rodaram aqui.

Os nomes das métricas são os mesmos da exportação anterior, por exemplo `success`, `dist_min`,
`dist_mean`, `diversity`, `coverage`, `l0_mean`, `redundancy_mean`, `implausibility_mean`,
`lof_mean`, `n_strategies` e `qd_score`. Em `by_seed.csv`, o sufixo diz a regra e o k:
`_at_10` (A), `_at_10_near` (B), `_at_10_loss` (C). O sufixo `_clean` indica os mesmos 10 depois
de desfazer as mudanças desnecessárias.

### O ótimo global (só existe na simulação)

Como a geometria é conhecida, dá para saber qual era o contrafactual mais próximo possível. Para
cada modelo e seed, o modelo foi avaliado numa grade fina sobre a caixa em que os métodos buscam:

- **Bases 2D:** 400 × 400.
- **Molas:** 64 × 64 × 320, a caixa inteira, incluindo o interior vazio do cilindro, onde o
  modelo só extrapola.

`oracle_instances.csv` tem uma linha por ponto explicado:

- `x_*`: o ponto.
- `opt_*`: o ótimo global, isto é, o contrafactual mais próximo na distância do artigo (Guidotti,
  com MAD). Se algum método achou um ponto mais perto que a resolução da grade, vale esse ponto.
- `d_global`: a distância até o ótimo.
- `regions_total`: quantas regiões conexas da classe favorável o modelo tem. Na RF entram as ilhas
  espúrias.

`oracle_per_instance.csv` tem uma linha por (método, ponto, orçamento). As médias estão em
`oracle_summary.csv`.

| Coluna | Significado |
| --- | --- |
| `excess_min` | distância do contrafactual mais próximo achado − `d_global` (0 = achou o ótimo global). **É a medida principal.** |
| `gap_min` | a mesma coisa como razão: distância ÷ `d_global` (1 = achou). Fica vazia quando `d_global` < 0,01: o ponto está quase na fronteira e a razão explode |
| `hit_global` | 1 se a distância achada ≤ 1,05 × `d_global` + 0,005 (a resolução da grade) |
| `regions_all` | quantas regiões distintas o conjunto inteiro alcança |
| `excess_at_10`, `gap_at_10` (e `_near`, `_loss`) | o mesmo, só nos 10 de cada regra (A, B, C) |
| `regions_at_10*` | quantas regiões distintas os 10 alcançam |
| `global_region_at_10*` | 1 se algum dos 10 está na região do ótimo global |

## codigo/

`prever.py` abre qualquer modelo e devolve a probabilidade da classe favorável para pontos
quaisquer.

```bash
pip install -r codigo/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python codigo/prever.py --base sim_espirais --seed 0 --modelo nn_tuned \
    --entrada pontos.csv --saida probs.csv
```

- **Entrada:** `pontos.csv` com as colunas `x1`, `x2` (e `x3` nas molas). Colunas a mais são
  ignoradas.
- **Saída:** o mesmo CSV com `prob_favoravel` e `pred` (1 = classe favorável).
- **Versões:** os modelos `.pkl` só abrem com o scikit-learn da versão do `requirements.txt`.
- **`cfqd/`:** o pacote do projeto, de onde o `prever.py` importa as classes dos modelos.

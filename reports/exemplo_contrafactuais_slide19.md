# Exemplo de contrafactuais: Adult Income (slide 19)

Dados reais do experimento principal. Modelo: floresta aleatória. Orçamento: 10.000 perguntas ao modelo.
Os 10 contrafactuais de menor perda do DiCE (regra C, k = 10), depois da limpeza (mudanças desnecessárias desfeitas).
Contrafactuais que ficaram iguais depois da limpeza aparecem uma vez só. Semente 9, pessoa 18463 do conjunto de teste.

Formato das tabelas, como no DiCE: uma linha por contrafactual e uma coluna por atributo. **"-" = igual à pessoa.**
Colunas com 🔒 são travadas (nunca mudam); idade e escolaridade só podem aumentar.
Estratégia = conjunto de atributos que muda.

## A pessoa

| idade | emprego | escolaridade | estado civil 🔒 | ocupação | relação 🔒 | raça 🔒 | sexo 🔒 | ganho capital | perda capital | horas/semana | país 🔒 | renda prevista |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 33 | Privado | 9 | Casado | Transporte | Marido | Branca | Masculino | 3.908 | 0 | 40 | EUA | **≤ 50K** (P(>50K) = 0,26) |

Pergunta: *o que mudar para o modelo prever renda > 50K?*

## Algoritmo genético do DiCE: 10 contrafactuais distintos, 1 estratégia

| # | idade | emprego | escolaridade | estado civil 🔒 | ocupação | relação 🔒 | raça 🔒 | sexo 🔒 | ganho capital | perda capital | horas/semana | país 🔒 | perda DiCE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | - | - | - | - | 5.241 | - | - | - | 0,017 |
| 2 | - | - | - | - | - | - | - | - | 5.320 | - | - | - | 0,017 |
| 3 | - | - | - | - | - | - | - | - | 5.340 | - | - | - | 0,018 |
| 4 | - | - | - | - | - | - | - | - | 5.944 | - | - | - | 0,018 |
| 5 | - | - | - | - | - | - | - | - | 6.153 | - | - | - | 0,018 |
| 6 | - | - | - | - | - | - | - | - | 6.673 | - | - | - | 0,018 |
| 7 | - | - | - | - | - | - | - | - | 7.127 | - | - | - | 0,019 |
| 8 | - | - | - | - | - | - | - | - | 7.168 | - | - | - | 0,019 |
| 9 | - | - | - | - | - | - | - | - | 7.324 | - | - | - | 0,019 |
| 10 | - | - | - | - | - | - | - | - | 7.554 | - | - | - | 0,019 |

## Busca aleatória: 10 contrafactuais distintos, 1 estratégia

| # | idade | emprego | escolaridade | estado civil 🔒 | ocupação | relação 🔒 | raça 🔒 | sexo 🔒 | ganho capital | perda capital | horas/semana | país 🔒 | perda DiCE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | - | - | - | - | 5.112 | - | - | - | 0,017 |
| 2 | - | - | - | - | - | - | - | - | 5.113 | - | - | - | 0,017 |
| 3 | - | - | - | - | - | - | - | - | 5.195 | - | - | - | 0,017 |
| 4 | - | - | - | - | - | - | - | - | 5.225 | - | - | - | 0,017 |
| 5 | - | - | - | - | - | - | - | - | 5.273 | - | - | - | 0,017 |
| 6 | - | - | - | - | - | - | - | - | 5.281 | - | - | - | 0,017 |
| 7 | - | - | - | - | - | - | - | - | 5.296 | - | - | - | 0,017 |
| 8 | - | - | - | - | - | - | - | - | 5.305 | - | - | - | 0,017 |
| 9 | - | - | - | - | - | - | - | - | 5.307 | - | - | - | 0,017 |
| 10 | - | - | - | - | - | - | - | - | 5.360 | - | - | - | 0,018 |

## MAP-Elites: 9 contrafactuais distintos, 5 estratégias

| # | idade | emprego | escolaridade | estado civil 🔒 | ocupação | relação 🔒 | raça 🔒 | sexo 🔒 | ganho capital | perda capital | horas/semana | país 🔒 | perda DiCE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | - | - | - | - | 6.038 | - | - | - | 0,018 |
| 2 | - | - | - | - | - | - | - | - | 13.376 | - | - | - | 0,022 |
| 3 | - | - | - | - | - | - | - | - | - | - | 69 | - | 0,022 |
| 4 | - | - | - | - | - | - | - | - | - | - | 76 | - | 0,024 |
| 5 | - | - | 12 | - | - | - | - | - | - | - | - | - | 0,028 |
| 6 | - | - | - | - | Vendas | - | - | - | 4.386 | - | - | - | 0,034 |
| 7 | - | - | - | - | - | - | - | - | 34.133 | - | - | - | 0,034 |
| 8 | - | - | - | - | - | - | - | - | 4.386 | - | 45 | - | 0,035 |
| 9 | - | - | - | - | Prof. especializado | - | - | - | 1.643 | - | - | - | 0,035 |

## Surprise: 9 contrafactuais distintos, 3 estratégias

| # | idade | emprego | escolaridade | estado civil 🔒 | ocupação | relação 🔒 | raça 🔒 | sexo 🔒 | ganho capital | perda capital | horas/semana | país 🔒 | perda DiCE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | - | - | - | - | 6.841 | - | - | - | 0,018 |
| 2 | - | - | - | - | - | - | - | - | 7.210 | - | - | - | 0,019 |
| 3 | - | - | - | - | - | - | - | - | 8.213 | - | - | - | 0,019 |
| 4 | - | - | - | - | - | - | - | - | 13.484 | - | - | - | 0,022 |
| 5 | - | - | - | - | - | - | - | - | 15.024 | - | - | - | 0,023 |
| 6 | - | - | - | - | - | - | - | - | 15.078 | - | - | - | 0,023 |
| 7 | - | - | - | - | - | - | - | - | 20.565 | - | - | - | 0,026 |
| 8 | - | - | - | - | - | - | - | - | - | - | 99 | - | 0,028 |
| 9 | 50 | - | - | - | - | - | - | - | - | - | 53 | - | 0,037 |

## Versão curta para o slide

Só as colunas que podem mudar. As travadas ficam de fora porque nunca mudam. Cinco contrafactuais de cada método.

**Pessoa:** 33 anos, Privado, escolaridade 9, Transporte, ganho de capital 3.908, perda de capital 0, 40 h/semana → **≤ 50K**

**Algoritmo genético do DiCE** (1 estratégia)

| # | idade | emprego | escolaridade | ocupação | ganho capital | perda capital | horas/semana |
|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | 5.241 | - | - |
| 2 | - | - | - | - | 5.944 | - | - |
| 3 | - | - | - | - | 6.673 | - | - |
| 4 | - | - | - | - | 7.168 | - | - |
| 5 | - | - | - | - | 7.554 | - | - |

**Busca aleatória** (1 estratégia)

| # | idade | emprego | escolaridade | ocupação | ganho capital | perda capital | horas/semana |
|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | 5.112 | - | - |
| 2 | - | - | - | - | 5.195 | - | - |
| 3 | - | - | - | - | 5.273 | - | - |
| 4 | - | - | - | - | 5.305 | - | - |
| 5 | - | - | - | - | 5.360 | - | - |

**MAP-Elites** (5 estratégias)

| # | idade | emprego | escolaridade | ocupação | ganho capital | perda capital | horas/semana |
|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | 6.038 | - | - |
| 2 | - | - | - | - | - | - | 69 |
| 3 | - | - | 12 | - | - | - | - |
| 4 | - | - | - | Vendas | 4.386 | - | - |
| 5 | - | - | - | - | 4.386 | - | 45 |

**Surprise** (3 estratégias)

| # | idade | emprego | escolaridade | ocupação | ganho capital | perda capital | horas/semana |
|---|---|---|---|---|---|---|---|
| 1 | - | - | - | - | 6.841 | - | - |
| 2 | - | - | - | - | 13.484 | - | - |
| 3 | - | - | - | - | 20.565 | - | - |
| 4 | - | - | - | - | - | - | 99 |
| 5 | 50 | - | - | - | - | - | 53 |

**Mensagem:** o algoritmo genético e a busca aleatória devolvem 10 variações de uma só resposta: "aumente o ganho de capital".
Os métodos de QD devolvem caminhos diferentes (horas, escolaridade, ocupação), com perda um pouco maior.
Perda média neste exemplo: aleatória 0,017, genético 0,018, surprise 0,024, MAP-Elites 0,028.

## Este exemplo no contexto (Adult, floresta aleatória: 10 sementes × 20 pessoas)

| | Algoritmo genético do DiCE | Busca aleatória | MAP-Elites | Surprise |
|---|---|---|---|---|
| Estratégias por pessoa (média) | 1,18 | 1,16 | 2,07 | 1,72 |
| Pessoas com mais estratégias que o genético | - | 4% | 44% | 36% |
| Diversidade depois da limpeza (mediana) | 0,013 | 0,002 | 0,059 | 0,159 |
| Perda DiCE média (mediana) | 0,021 | 0,021 | 0,022 | 0,027 |

Esta pessoa foi escolhida por mostrar bem a diferença: é um caso favorável, não o caso típico.
Na maioria das pessoas do Adult, todos os métodos mudam sobretudo o ganho de capital.

## Por que o surprise como segundo método de QD

Média nos conjuntos de dados reais (sem o COMPAS), três modelos, 10.000 perguntas, regra C, depois da limpeza:

| Método | Diversidade | Perda DiCE |
|---|---|---|
| Surprise | 0,525 | 0,032 |
| Novelty + surprise | 0,495 | 0,032 |
| NSLC | 0,487 | 0,027 |
| Novelty search | 0,470 | 0,031 |
| MAP-Elites | 0,356 | 0,027 |
| Algoritmo genético do DiCE | 0,141 | 0,026 |
| Busca aleatória | 0,156 | 0,020 |

Em diversidade, o surprise é o primeiro dos métodos de QD, e o MAP-Elites fica em quinto.
O MAP-Elites tem perda menor e, no Adult, mais estratégias por pessoa.
Se o critério for diversidade com a menor perda, o NSLC também é uma boa escolha.

Para refazer as tabelas: `.venv/bin/python scripts/example_counterfactuals.py 9 18463`

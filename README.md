# CFQD

**Replacing the selection of DiCE's genetic algorithm with Quality-Diversity: do the counterfactuals hold or improve?**

Course project for INFO7070 (Explainable Machine Learning, PPGInf/UFPR, Prof. Anderson Ara).
Working title: *Beyond Optimization: Benchmarking Quality-Diversity Algorithms for Counterfactual Explanations*.

## The question

DiCE (Mothilal et al. 2020; the genetic search of `dice-ml`) finds counterfactuals with a genetic
algorithm (GA). This project keeps DiCE as it is (its initialization, loss and crossover) and **replaces
only the GA's selection** with Quality-Diversity (QD) selection. Random search, with no selection at
all, is the sanity floor.

- **RQ1 (real datasets, `results/main/`):** does replacing the selection of DiCE's genetic algorithm with
  QD increase the diversity of the counterfactuals, and at what cost in quality (validity, proximity,
  DiCE's loss, plausibility)?
- **RQ2 (simulations, `simulation/`):** on datasets with local optima, where the best counterfactual is
  known, does QD find that optimum and reach more distinct target regions than DiCE's genetic algorithm?

## Methods

Phase 1 (the course project: presentation on 2026-12-03, full method on 2026-12-05): DiCE only.
Phase 2 (for a paper): MOC as a second base method, decided after phase 1.

| Name | Selection | What it tests |
| --- | --- | --- |
| `dice_genetic` | DiCE's GA exactly as in `dice-ml` 0.12 | the DiCE people use (reference) |
| `dice_genetic_fixed` | the same GA with its two bugs fixed | **the main comparison** |
| `dice_genetic_full` | DiCE's GA with its bugs, without the early stop | ablation: the bugs alone |
| `dice_genetic_fixed_early` | the fixed GA with DiCE's early stop (the faithful corrected DiCE) | ablation: the early stop alone |
| `dice_archive` | `dice_genetic_fixed` + returns every valid candidate it evaluated | does QD win only by keeping its history? |
| `dice_noselect` | no selection: parents drawn uniformly from the current population; returns every valid candidate | the selection floor: does any selection help? |
| `dice_map_elites` | MAP-Elites on the strategy × effort grid, quality = −DiCE loss | QD |
| `dice_ns` | novelty search on the continuous behavior vector | QD |
| `dice_nslc` | novelty + local competition, NSGA-II ranking | QD |
| `dice_surprise` | surprise search | QD |
| `dice_novelty_surprise` | 0.5 novelty + 0.5 surprise | QD |
| `random` | none: neighbors of x with 1-3 changes, every valid one kept | is naive sampling near x enough? |

Every DiCE variant (`cfqd/methods/dice.py`) runs inside `dice-ml`: the same KD-tree initialization
(nearest training points of the desired class), the same loss (hinge y-loss + 0.2 proximity +
0.2 sparsity), the same crossover and population size (10 × `total_CFs` = 100). Only the selection of
parents, and what is kept and returned, changes. `total_CFs` = 10, the k of the set metrics.

**DiCE's GA has two bugs** in `dice-ml` 0.12, fixed in `dice_genetic_fixed` and every variant built on it
(the QD ones use its mutation), and reported in the paper:

- continuous mutation draws `uniform(low, low)`, so it always sets the feature to its minimum
  (open upstream pull request [#472](https://github.com/interpretml/DiCE/pull/472)); the fix draws over
  [low, high] and rounds to the feature's decimal precision, as `dice-ml`'s own random init does (so
  integer features such as age stay integer);
- parents are drawn from the "first half" of a population that `np.unique` has re-sorted
  lexicographically, not from the fitter half (no upstream report found).

**Equal effort.** `dice-ml`'s GA stops once its best loss is stable for 5 generations, after a few
hundred queries out of 10,000 (German 548, Adult 446, GMC 378 on one instance). Every other variant,
the fixed GA included, searches until the budget or `dice-ml`'s limit of 500 generations.

**2×2 ablation.** The fixed GA differs from DiCE's in two things, the bugs and the early stop, and the
ablation separates them:

| | early stop (as `dice-ml`) | no early stop (equal effort) |
| --- | --- | --- |
| with the bugs | `dice_genetic` | `dice_genetic_full` |
| fixed | `dice_genetic_fixed_early` | `dice_genetic_fixed` |

A test checks that `dice_genetic_full` with the early stop switched on reproduces `dice_genetic`
exactly. Without the early stop, the buggy GA runs its 500 generations but, at a 10,000 budget, spends
only 400 to 900 queries on Adult, COMPAS, GMC and HELOC: its population stalls, and repeated rows are free
because each distinct row is charged once. On German Credit it spends the whole budget.

**Adapter rules shared by every variant:** each distinct row is charged once per explanation (DiCE
re-predicts its elites every generation); the KD-tree's predictions of the training set are free (the
training labels are treated as known); the KD initialization's random fallback is capped (uncapped, it
could spend the whole budget one row at a time); post-hoc sparsity is off (the comparison is about the
search); when the budget runs out a variant returns what it holds. DiCE's per-value label decoding
(95% of its run time) is replaced by a vectorized one that gives the same DataFrame (tested).

**QD variants.** Validity is a constraint: only valid candidates (DiCE's y-loss = 0) enter the archive or
the population; until one exists, parents come from the fitter half by DiCE's loss. Parents are drawn
uniformly from the archive (MAP-Elites) or the population (novelty family, μ = 50, k = 15, one archive
addition per generation). A child identical to a population member is not re-inserted (it is free, being
cached, and copies would crowd out diversity). MAP-Elites also keeps the valid counterfactuals that change
only ungrouped features (DiCE's GA keeps them too); the coverage metric ignores them. What each variant
returns: the 10 best of the last population (GA), every valid candidate evaluated (archive control), the
elites (MAP-Elites), archive + final population (novelty family).

**The two floors answer different questions.** `dice_noselect` keeps DiCE's initialization (training
points, so most features change) and crossover and removes selection: it is the floor of the selection
comparison, and it returns every valid candidate like the archive control, so the two differ only in
selection. `random` is outside DiCE: neighbors of x with 1-3 changes under the same constraints, which
asks whether naive sampling near x is already enough. Integer-valued features (detected from the data,
as `dice-ml` does) are rounded, so every method returns the same kind of values.

## What is measured

Every method returns a set of a different size (DiCE's GA its 10 elites, MAP-Elites one per cell, the
archive control and random search every valid candidate), so set-level metrics are taken on the
**same k = 10** counterfactuals for every method. Three rules pick them (column suffix), and a claim is
made only if it holds under all three:

| Rule | Suffix | Picks | Favors |
| --- | --- | --- | --- |
| A | `_at_10` | the closest to x, then farthest-point (`select_k`) | large sets, on diversity |
| B | `_at_10_near` | the 10 closest to x | proximity |
| C | `_at_10_loss` | the 10 of lowest DiCE loss (`DiceLoss`, tested equal to `dice-ml`'s) | DiCE's own criterion |

Rule C judges every method, random search included, by the yardstick DiCE itself optimizes; for the GA,
whose 10 elites are its lowest-loss members, it changes nothing.

Metrics follow Guidotti (2024), reported **side by side with a ranking per metric**, plus a distance ×
diversity plot per method (diversity alone rewards large changes):

| Guidotti (2024) | Column |
| --- | --- |
| size | `n_valid` |
| validity | `success`, `validity` |
| dissimilarity (distance, count) | `dist_mean_at_10*`, `dist_min`, `l0_mean_at_10*`, `dice_loss_mean_at_10*` |
| implausibility | `implausibility_mean_at_10*` |
| discriminative power | to implement |
| actionability | `violations` |
| diversity (distance, count) | `diversity_at_10*`, `count_diversity_at_10*` |
| runtime | `seconds` |

Instability (Guidotti's last metric) is left out: it needs the explanation of neighbors of every
instance, about twice the cost of a run. Secondary: `coverage` and `coverage_shuffled` (the
strategy × effort grid, with the YAML groups and reshuffled; MAP-Elites searches with this grid, so it
favors it), `n_strategies_at_10*` (how many distinct strategies the 10 hold, on the same grid groups, so it
favors MAP-Elites too), `redundancy_mean_at_10*` (CARLA's redundancy: how many changed features could go
back to x without losing the desired class, the changes post-hoc sparsity would remove; added after the main run
and computed from its saved counterfactuals by `scripts/backfill_metrics.py`), LOF and yNN. `qd_score` (the sum of 1 / (1 + distance) over the occupied cells) is computed for
every method but reported only among the QD variants: it grows with the size of the set, so it does not compare
them with the GA (at most 10) or the controls.

**Before and after cleanup.** Every rule's 10 are also measured after a post-hoc cleanup
(`evaluation.revert_unneeded`): each change that can go back to x keeping the desired class is undone, costliest
first, until none can, so redundancy becomes 0. Columns `<metric>_clean_at_10*` (distance, L0, DiCE loss,
diversity, count diversity, implausibility, strategies, `n_distinct`, redundancy) sit beside the same 10 before
cleanup (`<metric>_at_10*`). The question it answers: is the extra diversity of a method real, or made of changes
nobody needs? The cleanup is broader than `dice-ml`'s post-hoc sparsity, which only moves small changes of
continuous features (up to the 10% quantile of their deviations, capped at the MAD) and leaves categorical ones.
It uses uncounted predictions (it runs after the search), like the redundancy metric. Added on 2026-12-02 and
computed for the main run from its saved counterfactuals (`scripts/backfill_metrics.py`).

(`*` = the three rules.)

**Statistics (planned):** paired comparisons of each QD variant against `dice_genetic_fixed` and
against `dice_noselect`, Holm-corrected, over (dataset, model) blocks with seeds averaged; Friedman
across all methods as a summary.

## Data

| Dataset | Source | Role |
| --- | --- | --- |
| South German Credit | UCI 522 | main |
| Adult | UCI 2 | main |
| HELOC | OpenML 45554 v2 | main |
| Give Me Some Credit | OpenML 45577 | main |
| COMPAS | ProPublica, Guidotti's actionability (`compas_guidotti.yaml`) | appendix |

COMPAS stays out of the main comparison because the strategy × effort grid barely varies there. Its only
actionable features are the counts of past offenses, and only under Guidotti's reading: under a strict one
(`compas.yaml`, past offenses cannot be reversed) nothing is actionable and the grid is empty. Even under
Guidotti's reading they form a single group, so the strategy axis has 3 cells, against 27 (GMC) and 81 in the
other datasets. Its results go to the appendix.

`data/manifest.jsonl` pins id, version and md5 of every dataset. Explained models: logistic
regression, random forest and a small MLP, all with balanced class weights and fixed hyperparameters
(see Decisions). GMC drops the rows with
`MonthlyIncome` ≤ 1 (1.9%): there `DebtRatio` = debt / income is the absolute debt, which stretched its
range to 1,782; after the drop the range is 0-3.2.

## Status

| Run | Code | State |
| --- | --- | --- |
| Main: 5 datasets × 3 models × 10 seeds × 10 methods = 1,500 configurations | `e9a2b78` | complete, no failures; `results/main/` |
| 2×2 ablation (`dice_genetic_full`, `dice_genetic_fixed_early`): 300 more, 1,800 in all | `340cb89` | complete on 2026-12-03, no failures, same cached models; `results/main/` |

Preliminary reading of the main run at 10,000 queries, before the paired statistics: QD selection
raises diversity, but on the real datasets it also moves farther from x and raises DiCE's loss;
MAP-Elites is the best balance (rule C: diversity 0.54 against 0.24 for `dice_genetic_fixed`, loss
0.046 against 0.040). The fixed GA converges on a single point: the bugs of the
original worked as an accidental source of diversity. Part of the diversity of NS and surprise is unnecessary
change: under rule C their 10 carry 4.3 and 5.4 changed features that could go back to x keeping the decision,
against 1.4 for the fixed GA and 1.5 for MAP-Elites (`redundancy_mean_at_10_loss`). After the cleanup
(`<metric>_clean_at_10_loss`), every method's 10 keep 1.6 to 1.8 changed features. The advantage of NS and
surprise shrinks but stays: diversity 0.47 and 0.53 against 0.14 for the fixed GA and 0.36 for MAP-Elites,
above the fixed GA in all 12 dataset × model cells (COMPAS aside), and in rules A and B too; distinct strategies
3.2 and 3.4 against 1.6 for the fixed GA and 3.1 for MAP-Elites. Most of their extra cost goes away: distance
0.44 and 0.48 against 0.39, implausibility 0.60 and 0.63 against 0.57. Cleaning can merge counterfactuals: 7.5
of NS's 10 stay distinct, 8.5 of surprise's, 7.2 for the fixed GA.

Preliminary reading of the 2×2 ablation at 10,000 queries (mean over the 12 dataset × model cells, COMPAS
aside), before the paired statistics:

| | success | best DiCE loss | changed features (rule B) | queries spent |
| --- | --- | --- | --- | --- |
| `dice_genetic` (bugs, early stop) | 0.929 | 0.076 | 6.0 | 780 |
| `dice_genetic_full` (bugs, no early stop) | 0.929 | 0.074 | 5.8 | 2,990 |
| `dice_genetic_fixed_early` (fixed, early stop) | 0.987 | 0.059 | 5.0 | 1,259 |
| `dice_genetic_fixed` (fixed, no early stop) | 0.985 | 0.039 | 3.0 | 9,969 |

- **With the bugs, a longer search changes nothing:** the population stalls.
- **The success gain comes from the fixes alone** (GMC 0.81 → 0.95, HELOC 0.91 → 1.00).
- **DiCE's own objective (the best loss) improves with both** changes: the fixes, then the longer
  search.
- **The minimum distance to x does not follow the loss:** the GA optimizes DiCE's loss (with its
  sparsity term), not Guidotti's distance. It falls on Adult (0.66 → 0.10) and German (0.34 → 0.18)
  and rises on GMC and HELOC.
- On COMPAS (appendix) the pattern is the same: success 0.84 → 0.90 with the fixes, minimum distance
  1.66 → 2.19.

## Layout

```text
cfqd/
├── schema.py  datasets.py  models.py  model.py   data, explained models, query counter
├── operators.py  descriptor.py  archive.py        constraint repair, strategy × effort grid, archive
├── metrics.py  evaluation.py                      distances, plausibility, k-matched selection
├── experiment.py  aggregate.py                    batch runner, per-instance summary, aggregated tables
└── methods/  dice.py  random_search.py  selection.py   DiCE and its QD variants; random search; selection helpers
configs/        datasets; experiments/ main, smoke
scripts/        run_batch.py, aggregate_results.py, backfill_metrics.py
simulation/     the five synthetic geometries of Vitor's PDF: a separate experiment (its own README)
tests/          pytest suite
notebooks/      dataset and model checks (T5, T6)
paper/          the paper draft (target ACM TELO; its own README)
```

## How to run

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu   # Python 3.12
python -m pytest -q tests
python scripts/run_batch.py --config configs/experiments/smoke.yaml --jobs 8      # minutes
python scripts/run_batch.py --config configs/experiments/main.yaml --dry-run
python scripts/run_batch.py --config configs/experiments/main.yaml --jobs 22      # resumable
```

Results go to `results/<experiment>/`: `summary/` (one row per instance × budget), `runs/` (one row
per counterfactual) and one manifest per configuration (code version, data md5, parameters, library
versions). `python scripts/aggregate_results.py results/main` writes `aggregate/by_seed.csv` (mean over
the instances, per dataset × model × method × seed × budget, the input of the paired statistics) and
`aggregate/table.csv` (mean and standard deviation over seeds, one row per metric, rule and k). Only the
manifest and `aggregate/` are versioned; a single counterfactual counts as diversity 0 there. Each
configuration runs single-threaded (`threadpool_limits(1)`); parallelism is across configurations.

## Decisions

- **Distance: Guidotti (2024), with MAD.** d(x, c) = (1/d) · [Σ |Δ| / MAD over numeric and ordinal
  features + number of changed nominal features], the standard of Wachter et al. (2017) and DiCE. MAD
  rather than the feature's range because a range stretched by outliers makes absurd moves look cheap.
  Ordinals count levels (moving 3 levels costs 3 times moving 1), assuming equally spaced levels.
- **Grid-blind diversity only.** An "alternative grid" (which groups changed × number of changes) was
  dropped on 2026-11-28: it is a coarsening of the MAP-Elites grid, so it favored MAP-Elites.
- **Changed after the first look at results** (2026-11-28), and reported as such: the metric set is now
  Guidotti's (it replaced a set fixed earlier the same day, together with the redesign around DiCE);
  selection rules B and C; `dice_noselect`; the fixed GA searching until the budget instead of stopping early.
  The 2×2 ablation was added on 2026-11-29, after the same look.
- **Simulations, separate from the main study.** The routes and bimodal simulations were removed on
  2026-11-29 (git history up to commit `d9a97b7`), and a redesign with other synthetic geometries was
  dropped on 2026-11-30. On 2026-12-02 the five geometries of Vitor's PDF ("Bases simuladas com
  ótimos locais") came back as a separate experiment in `simulation/` (see its README).
  - Same grid and metrics as the main run, plus a fourth model only there, `nn_tuned`, and an oracle
    for the global optimum.
  - Results go to `results/simulation/` (not versioned). The study itself stays on the real datasets.
- **Post-hoc sparsity is off** inside every search (`dice-ml`'s default is 0.1), so the comparison is about the
  search. Its effect is measured afterwards instead, by cleaning the final 10 of every method the same way
  (`_clean` columns, above).
- **Explained models are not tuned.** Fixed hyperparameters (`cfqd/models.py`, `DEFAULTS`), the same
  for every dataset and seed: logistic regression C = 1; random forest with 100 trees and minimum leaf 5; MLP
  32-16, Adam lr 1e-3, early stopping on 10% of the train set. The only choice made on purpose is the
  balanced class weights (2026-11-28). The study compares counterfactual methods on the same black box, not
  classifiers:
  - every method explains the same model in each dataset × seed, so tuning would move the boundary for all
    of them alike;
  - tuning per seed could pick a different architecture per seed and mix model variance into the comparison;
  - robustness to the model comes from three boundary shapes (linear, axis-aligned steps, smooth non-linear).

  Test balanced accuracy is in the range of Guidotti (2024), and `lr` ≈ `nn` on every dataset. The
  simulations' `nn_tuned` is the one exception: there the 32-16 MLP did not learn two geometries (accuracy
  ~0.5).
- **Model cache:** `models/<dataset>/seed<k>/params.json` stores the training parameters and a hash of
  the training data; a model trained with other parameters or on other data is retrained.

The earlier design (one shared pipeline with a GA family and a QD family, 8 methods) is in the git
history up to commit `d9b73ba`.

## Open issues

- [ ] Statistics script; discriminative power; the distance × diversity plot under the three rules
  and at every budget.
- [ ] Feasible cells are counted per dataset, not per instance (coverage is a lower bound).
- [ ] German Credit: models are only 2-4 points above the majority class (0.70) in test accuracy on average
  (`lr` 0.72, `rf` 0.74, `nn` 0.72), and below it in seeds 0 and 4.
- [ ] Paper (`paper/`, target ACM TELO): results, contributions and conclusion wait for the paired
  statistics; the TELO rules are summarized in `paper/README.md`, and the abstract limit is still to
  check (the draft has 251 words).
- [ ] `notebooks/01`, `02` hold outputs from before class weights and the GMC cleaning (the cells that
  listed the simulations were cleared); re-run them.
- [ ] Gradient DiCE (Mothilal et al. 2020; `dice-ml` `method="gradient"`) as an extra baseline, after the course
  delivery: the DiCE of the paper, and the only method here with diversity as a penalty term (DPP), which is
  what the introduction says QD improves on. Only for the differentiable models (LR and MLP, both PyTorch here):
  random forests and other tree-based models have no gradient and stay out of this comparison. The idea is to
  add it for some datasets first, after a pilot (German Credit, LR, seed 0). It sits outside the query budget
  (it reads gradients, not only predictions), runs to convergence, and may break the increase-only constraints.
- [ ] Phase 2: MOC as a second base method (Python port or R).

## Division of work

| Who | Part |
| --- | --- |
| Mary | methods (`methods/`), descriptor, archive, evaluation |
| Marcelo | datasets, models, batch runner |
| Vitor | metrics, statistics |
| Israel | analysis, literature review, writing |

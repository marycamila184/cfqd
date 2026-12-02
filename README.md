# CFQD

**Replacing the selection of DiCE's genetic algorithm with Quality-Diversity: do the counterfactuals hold or improve?**

Course project for INFO7070 (Explainable Machine Learning, PPGInf/UFPR, Prof. Anderson Ara).
Working title: *Beyond Optimization: Benchmarking Quality-Diversity Algorithms for Counterfactual Explanations*.

## The question

DiCE (Mothilal et al. 2020; the genetic search of `dice-ml`) finds counterfactuals with a genetic
algorithm (GA). This project keeps DiCE as it is (its initialization, loss and crossover) and **replaces
only the GA's selection** with Quality-Diversity (QD) selection. Random search, with no selection at
all, is the sanity floor.

- **RQ1:** in DiCE, does QD selection keep the quality of the counterfactuals and increase their
  diversity?
- **RQ2:** which QD mechanism works best (MAP-Elites, NS, NSLC, surprise, novelty + surprise), and does
  it depend on the dataset and the model?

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
exactly. Without the early stop, the buggy GA runs its 500 generations but spends only about 300
queries: its population stalls, and repeated rows are free because each distinct row is charged once.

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
favors it), LOF and yNN. `qd_score` (the sum of 1 / (1 + distance) over the occupied cells) is computed for
every method but reported only among the QD variants: it grows with the size of the set, so it does not compare
them with the GA (at most 10) or the controls.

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

`data/manifest.jsonl` pins id, version and md5 of every dataset. Explained models: logistic
regression, random forest and a small MLP, all with balanced class weights. GMC drops the rows with
`MonthlyIncome` ≤ 1 (1.9%): there `DebtRatio` = debt / income is the absolute debt, which stretched its
range to 1,782; after the drop the range is 0-3.2.

## Status

| Run | Code | State |
| --- | --- | --- |
| Main: 5 datasets × 3 models × 10 seeds × 10 methods = 1,500 configurations | `e9a2b78` | complete, no failures; `results/main/` |
| 2×2 ablation (`dice_genetic_full`, `dice_genetic_fixed_early`) | `d9a97b7` | implemented and tested, not run yet (the first attempt was stopped); both are listed in `main.yaml`, so resuming the main run adds their 300 configurations |

Preliminary reading of the main run at 10,000 queries, before the paired statistics: QD selection
raises diversity, but on the real datasets it also moves farther from x and raises DiCE's loss;
MAP-Elites is the best balance (rule C: diversity 0.54 against 0.24 for `dice_genetic_fixed`, loss
0.046 against 0.040). The fixed GA converges on a single point: the bugs of the
original worked as an accidental source of diversity.

## Layout

```text
cfqd/
├── schema.py  datasets.py  models.py  model.py   data, explained models, query counter
├── operators.py  descriptor.py  archive.py        constraint repair, strategy × effort grid, archive
├── metrics.py  evaluation.py                      distances, plausibility, k-matched selection
├── experiment.py  aggregate.py                    batch runner, per-instance summary, aggregated tables
└── methods/  dice.py  random_search.py  selection.py   DiCE and its QD variants; random search; selection helpers
configs/        datasets; experiments/ main, smoke
scripts/        run_batch.py, aggregate_results.py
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
- **No simulations.** The routes and bimodal simulations were removed on 2026-11-29 (they are in the
  git history up to commit `d9a97b7`), and a redesign with other synthetic geometries was tried and
  dropped on 2026-11-30. The study stays on DiCE with QD against the methods without QD on the real
  datasets.
- **Post-hoc sparsity is off** for every method (`dice-ml`'s default is 0.1). GA against QD stays fair,
  but DiCE against random search does not: see the open issues.
- **Model cache:** `models/<dataset>/seed<k>/params.json` stores the training parameters and a hash of
  the training data; a model trained with other parameters or on other data is retrained.

The earlier design (one shared pipeline with a GA family and a QD family, 8 methods) is in the git
history up to commit `d9b73ba`.

## Open issues

- [ ] Run the 2×2 ablation on the real datasets.
- [ ] Decide on post-hoc sparsity: apply `dice-ml`'s step to the final 10 of every method and report
  before and after (possible offline, from the saved counterfactuals).
- [ ] Statistics script; discriminative power; the distance × diversity plot under the three rules
  and at every budget.
- [ ] Feasible cells are counted per dataset, not per instance (coverage is a lower bound).
- [ ] German Credit models stay below the majority class even with class weights.
- [ ] Paper (`paper/`, target ACM TELO): results, contributions and conclusion wait for the paired
  statistics; the TELO rules are summarized in `paper/README.md`, and the abstract limit is still to
  check (the draft has 251 words).
- [ ] `notebooks/01`, `02` hold outputs from before class weights and the GMC cleaning (the cells that
  listed the simulations were cleared); re-run them.
- [ ] Phase 2: MOC as a second base method (Python port or R).

## Division of work

| Who | Part |
| --- | --- |
| Mary | methods (`methods/`), descriptor, archive, evaluation |
| Marcelo | datasets, models, batch runner |
| Vitor | metrics, statistics |
| Israel | analysis, literature review, writing |

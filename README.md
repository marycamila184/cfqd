# CFQD

**Swapping the genetic algorithm for Quality-Diversity in counterfactual search: do the results hold or improve?**

Course project for INFO7070 (Explainable Machine Learning, PPGInf/UFPR, Prof. Anderson Ara).
Working title: *Beyond Optimization: Benchmarking Quality-Diversity Algorithms for Counterfactual Explanations*.

## The question

Many counterfactual methods search with a genetic algorithm (GA). This project replaces the GA's
**selection** with Quality-Diversity (QD) selection and keeps **everything else fixed**: the same
initial population, variation operators, fitness, validity rule and query budget. Any difference in
the results is then caused by the selection mechanism alone.

- **RQ1:** does QD selection keep the quality of the counterfactuals (validity, proximity,
  sparsity, plausibility) and increase the diversity of change strategies?
- **RQ2:** which QD mechanism works best, and does it depend on the dataset and the model?

## Methods

All methods run on one pipeline, `cfqd/methods/_qd.py`. Only selection differs.

| Family | Name | Selection |
| --- | --- | --- |
| GA | `ga` | elitist (mu + lambda): the 50 fittest survive |
| GA | `ga_sharing` | the same, ranked by shared fitness (niching, Goldberg & Richardson 1987) |
| GA | `moc_shared` | MOC's NSGA-II on its objectives: distance, changed features, distance to the data (Dandl et al. 2020) |
| QD | `map_elites` | the best solution in each cell of the strategy × effort grid |
| QD | `ns` | novelty only (Lehman & Stanley 2011) |
| QD | `nslc` | novelty + local competition, NSGA-II ranking |
| QD | `surprise` | deviation from the predicted behavior (Gravina et al. 2016) |
| QD | `novelty_surprise` | 0.5 novelty + 0.5 surprise |

Shared by all: 200 initial neighbors of x with 1-3 changes, batches of 50, uniform crossover
(p = 0.3), constraint-aware mutation (ordinal ±1, nominal always changes, p = 0.1 of reverting one
change, no row queried twice), fitness 1 / (1 + d(x, c) + d_nn(c)) with d the Guidotti distance and d_nn
the distance to the closest real point of the desired class, only valid candidates kept, budget in model
queries. GA methods return their final population (MOC: its first Pareto front); NS, NSLC
and surprise return their archive plus final population; MAP-Elites returns its elites.

## What is measured

Each method returns a different number of counterfactuals (MOC ~15, GA 50, QD ~90), so set-level
metrics are taken on the **same k** for every method (k = 1, 5, 10), chosen by one grid-blind rule.

**Primary metrics, fixed on 2026-11-28 before any run of the final grid** (everything else is secondary):

| Part of the question | Primary | Secondary |
| --- | --- | --- |
| quality holds? | `success`, `dist_min`, `implausibility_mean_at_10`, `l0_mean_at_10` | `lof_outlier_frac_at_10`, `ynn_mean`, `redundancy_mean` |
| diversity improves? | `coverage_alt_at_10` (a grid no method searches with), `diversity_at_10`, `count_diversity_at_10` (DiCE's two diversity metrics) | `coverage_at_10`, `coverage` |
| robustness | `coverage_shuffled` (YAML groups reassigned at random), `coverage_closed` (no open effort bin), `coverage_plausible` (LOF inliers only) |
| simulation, routes | `route_recall`, `far_routes_found`, `cf_on_no_true_route` |
| simulation, bimodal | `optimal_mode_found`, `local_only`, `modes_found`, `optimum_excess` (RF and NN; LR cannot represent the narrow box and is reported apart) |

The simulation metrics are also taken on the same k (`route_recall_at_10`, `optimal_mode_found_at_10`, ...;
`experiment.truth_at_k`). This check was added on 2026-11-28 **after** the first look at the simulation
results, because the whole-set metrics credit a method for the size of its set (NS returns ~250
counterfactuals, GA 50, MAP-Elites ~15). It is reported next to the primary metrics, not in place of
them; `scripts/simulation_at_k.py` recomputed it for the finished runs from `runs/` (`summary_at_k.csv`).
A second post-hoc check, `route_recall_single`, counts a route only when a counterfactual satisfies that
route alone: about half of the NS family's counterfactuals change ~8 of 10 features and land on several
routes at once, which `route_recall` counts as several strategies.

The strategy × effort grid is the one MAP-Elites searches, so `coverage` favors it; the grid-blind
columns are the fair diversity measures. Validity and constraint violations are not compared: every
method keeps only valid, repaired candidates.

**Statistics (planned):** average the seeds within each (dataset, model) block, then Friedman +
Nemenyi across methods, with Holm correction across the primary metrics.

## Data

| Dataset | Source | Role |
| --- | --- | --- |
| South German Credit | UCI 522 | main |
| Adult | UCI 2 | main |
| HELOC | OpenML 45554 v2 | main |
| Give Me Some Credit | OpenML 45577 | main |
| COMPAS | ProPublica, Guidotti's actionability (`compas_guidotti.yaml`) | appendix |
| Routes | `configs/simulation.yaml` (+ `_shuffled`), frozen 2026-11-20 | known strategies |
| Bimodal | `configs/simulation_bimodal.yaml`, frozen 2026-11-28 | local vs global optimum |

`data/manifest.jsonl` pins id, version and md5 of every dataset. Explained models: logistic
regression, random forest and a small MLP, all with balanced class weights. GMC drops the rows with
`MonthlyIncome` ≤ 1 (1.9%): there `DebtRatio` = debt / income is the absolute debt, which stretched its
range to 1,782 and made every mutation of it a jump of ~178; after the drop the range is 0-3.2.

## Layout

```text
cfqd/
├── schema.py  datasets.py  models.py  model.py   data, explained models, query counter
├── operators.py  descriptor.py  archive.py        variation, strategy × effort grid, archive
├── metrics.py  evaluation.py                      distances, plausibility, k-matched selection, alt grid
├── simulation.py                                  routes and bimodal generators + ground truth
├── experiment.py                                  batch runner and per-instance summary
└── methods/  _qd.py  genetic.py  moc.py  map_elites.py  novelty.py  surprise.py
configs/        datasets; experiments/ main, simulation_routes, simulation_bimodal, smoke
scripts/        run_batch.py, compare_runs.py, simulation_at_k.py, build_report_data.py
tests/          pytest suite
```

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_batch.py --config configs/experiments/smoke.yaml --jobs 8      # minutes
python scripts/run_batch.py --config configs/experiments/main.yaml --dry-run      # 1,200 configurations
python scripts/run_batch.py --config configs/experiments/main.yaml --jobs 22      # resumable
```

Results go to `results/<experiment>/`: `summary/` (one row per instance × budget), `runs/` (one row
per counterfactual) and one manifest per configuration (code version, data md5, parameters).

## Decisions

- **Only selection differs.** A new method subclasses `PopulationQD` (or `QDSearch`) and overrides
  `_select`; it inherits initialization, variation, evaluation, fitness and budget.
- **Fitness `plausible`** (`cfqd/fitness.py`, `fitness:` in the configs). With proximity alone the fitness
  repeated the effort axis of the grid, so inside a cell it only meant "a bit closer"; adding the distance
  to the closest real favorable point makes it measure realism. `fitness: proximity` restores the original.
- **Distance: Guidotti (2024), with MAD.** d(x, c) = (1/d) · [Σ |Δ| / MAD over numeric and ordinal
  features + number of changed nominal features]. It is the standard of Wachter et al. (2017) and DiCE,
  and every method shares it, so it does not favor GA or QD. MAD rather than the feature's range
  (Gower, used by MOC) because a range stretched by outliers makes absurd moves look cheap.
  **Ordinals count levels** (2026-11-28): moving 3 levels costs 3 times moving 1, assuming equally
  spaced levels; before, any ordinal change cost the same as a nominal one. The fitness, the effort
  axis and the distance metrics all use this one distance.
- **NS, NSLC and surprise do not see the grid.** Their behavior space is continuous: per group the net
  change and the share of changed features, plus tanh(effort). Bounding the effort stopped novelty from
  rewarding ever larger changes (pilot: NSLC coverage 0.18 -> 0.26).
- **`moc_shared` deviates from MOC on purpose:** shared operators and initialization, Guidotti instead
  of Gower distance, validity as a constraint (so its prediction objective is always 0).
- **Operator options** were picked on a pilot that used seeds 0-1, which are also evaluated.
- **Simulations are frozen** before any method is run on them; a change needs a new file.
- **Model cache:** `models/<dataset>/seed<k>/params.json` stores the training parameters and a hash of
  the training data; a model trained with other parameters or on other data is retrained.

## Open issues

- [ ] Integer-valued features (age, counts) are mutated to fractional values.
- [ ] Feasible cells are counted per dataset, not per instance (coverage is a lower bound).
- [ ] German Credit models stay below the majority class even with class weights.
- [ ] Statistics script; results page (`report/`) and write-up (`reports/`) to regenerate.
- [ ] The paper draft (`paper/`) still states the old research questions.

## Division of work

| Who | Part |
| --- | --- |
| Mary | methods (`methods/`), operators, descriptor, archive, evaluation, simulations |
| Marcelo | datasets, models, batch runner |
| Vitor | metrics, statistics |
| Israel | analysis, literature review, writing |

# Simulations

The five geometries of Vitor's "Bases simuladas com ótimos locais para contrafactuais"
(2026-11-29), run through the same pipeline and grid as the main experiment (3 models × 12 methods
× 10 seeds × 5 budgets × 20 points), plus a fourth model only here, `nn_tuned`. Question: where DiCE's local search should get stuck in local
optima (disconnected target regions, a bimodal target density, oscillating boundaries), does QD
selection do better than DiCE's?

| Dataset | PDF case | Rows | Features | y = 1 |
| --- | --- | --- | --- | --- |
| `sim_gauss_vale` | 1, valley gaussians | 1,500 | x1, x2 | A |
| `sim_gauss_acima` | 2, gaussians with B above | 3,000 | x1, x2 | A |
| `sim_senoides` | 3, crossed sinusoids | 2,000 | x1, x2 | 1 |
| `sim_espirais` | 4, spirals (port of `mlbench.spirals`) | 10,000 | x1, x2 | 1 |
| `sim_molas` | 5, 3D springs | 10,000 | x1, x2, x3 | 1 |

```bash
.venv/bin/python simulation/generate.py                                         # data/processed/sim_*
.venv/bin/python simulation/train_tuned.py --jobs 22                            # nn_tuned, in parallel
.venv/bin/python scripts/run_batch.py --config simulation/experiment.yaml --jobs 22   # results/simulation/
.venv/bin/python scripts/aggregate_results.py results/simulation                # same tables as main
.venv/bin/python simulation/oracle.py --jobs 22                                 # global optimum, regions
.venv/bin/python simulation/export.py --jobs 16                                 # ../cfqd_vitor/simulacoes
```

`simulation/smoke.yaml` runs the whole grid on 2 points, seed 0, budget 10,000 (about a minute).

Files: `configs/` (one YAML per geometry, found by `cfqd.datasets.config_path`), `generate.py`,
`experiment.yaml`, `train_tuned.py`, `oracle.py` (the metrics only a simulation allows: excess
distance and gap to the global optimum,
found by exhaustive search on a fine grid, and target regions reached; see its docstring),
`export.py` + `LEIAME_export.md` + `prever.py` (Vitor's panel), `data_manifest.jsonl` (md5 of each
generated sample, generation seed 123).

Same metrics as the main run, plus the oracle's. Known limits: LR represents none of these
geometries (except roughly case 2), and the main run's MLP (32-16) does not learn the spirals or
the springs (test accuracy about 0.5).

`nn_tuned` (`cfqd/models.py`, `DEFAULTS["nn_tuned"]`) is an MLP whose architecture and learning
rate are chosen on the train set alone:
- 8 candidates: 32-16, 64-64, 128³ or 256³, each with lr 1e-3 or 3e-3;
- a stratified 20% holdout of train, scored by balanced accuracy;
- the smallest network within 0.01 of the best wins, then it is retrained on the whole train set;
- the trials are saved in `models/<dataset>/seed<k>/tuning_nn_tuned.json`.

The lr/rf/nn models are the main run's, unchanged. The nn_tuned configurations ran after
`cfqd/models.py` gained it, so their manifests carry a different code hash than the first 1,800.

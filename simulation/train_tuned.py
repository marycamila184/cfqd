"""Train the simulations' fourth model, ``nn_tuned`` (cfqd.models.DEFAULTS["nn_tuned"]), for every
(dataset, seed) in parallel, before the runner needs it (run_batch trains missing models serially).

    .venv/bin/python simulation/train_tuned.py --jobs 22

Writes models/<dataset>/seed<k>/mlp_tuned.pt, tuning_nn_tuned.json (every trial on the holdout
of the train set and the chosen one) and the nn_tuned entry of params.json / metrics.json, then
prints the chosen architecture and test accuracy per dataset and seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cfqd import datasets as D, models as M  # noqa: E402
from cfqd.experiment import load_experiment  # noqa: E402

KIND = "nn_tuned"


def one(task):
    import torch
    torch.set_num_threads(1)
    name, seed, params = task
    ds = D.load_dataset(name, seed=seed)
    model = M.get_model(ds, KIND, params)
    d = M.model_dir(name, seed)
    tun = json.loads((d / f"tuning_{KIND}.json").read_text())
    met = json.loads((d / "metrics.json").read_text())[KIND]
    return dict(dataset=name, seed=seed, hidden="-".join(map(str, tun["chosen"]["hidden"])),
                lr=tun["chosen"]["lr"], val_bal_acc=round(tun["best_val_balanced_acc"], 3),
                acc_test=round(met["acc_test"], 3), bal_acc_test=round(met["balanced_acc_test"], 3),
                kind=model.kind)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "simulation" / "experiment.yaml"))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    exp = load_experiment(a.config)
    params = exp["model_params"].get(KIND)
    # the biggest datasets first, so they do not end up alone at the tail
    names = sorted(exp["datasets"], key=lambda n: -len(D.load_dataset(n, seed=0).y))
    tasks = [(n, s, params) for n in names for s in exp["seeds"]]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(one, tasks))
    df = pd.DataFrame(rows).sort_values(["dataset", "seed"])
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

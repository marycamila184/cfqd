"""Generate the five simulated geometries of Vitor's "Bases simuladas com ótimos locais para
contrafactuais" (2026-11-29) and cache them where cfqd.datasets.load_dataset finds them.

    .venv/bin/python simulation/generate.py            # all five, skip the ones already built
    .venv/bin/python simulation/generate.py --force

Python port with the PDF's parameters. R's random numbers cannot be reproduced, so these samples
are the reference ones (exported to Vitor). One fixed generation seed; the per-seed 70/30 split
is done by the pipeline, as for the real datasets.

Writes data/processed/<name>/data.parquet (x1, x2[, x3], y with 1 = favorable class),
data/processed/<name>/meta.json and simulation/data_manifest.jsonl (md5 of each sample).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cfqd import datasets as D  # noqa: E402

GEN_SEED = 123          # the PDF's set.seed(123)
NAMES = ["sim_gauss_vale", "sim_gauss_acima", "sim_senoides", "sim_espirais", "sim_molas"]


def _mvn(rng, n, mu, var):
    return rng.normal(loc=mu, scale=np.sqrt(var), size=(n, 2))


def gauss_vale(rng):
    """Case 1: A = 1/2 N((-1.4,0), .40 I) + 1/2 N((1.6,0), .40 I); B = N((0,0), .15 I); 500 each."""
    n = 500
    X = np.vstack([_mvn(rng, n, [-1.4, 0], 0.40), _mvn(rng, n, [1.6, 0], 0.40),
                   _mvn(rng, n, [0.0, 0], 0.15)])
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "classe": ["A"] * 2 * n + ["B"] * n})


def gauss_acima(rng):
    """Case 2: A = 1/2 N((-1.5,0), .25 I) + 1/2 N((1.5,0), .25 I); B = N((0,1.5), .20 I); 1,000 each."""
    n = 1000
    X = np.vstack([_mvn(rng, n, [-1.5, 0], 0.25), _mvn(rng, n, [1.5, 0], 0.25),
                   _mvn(rng, n, [0.0, 1.5], 0.20)])
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "classe": ["A"] * 2 * n + ["B"] * n})


def senoides(rng):
    """Case 3: x1 ~ U(0, 8); x2 = +2 sin(x1) + e (class 1), -2 sin(x1) + e (class 2); e ~ N(0, .5^2)."""
    n, sd = 1000, 0.5
    parts = []
    for cls, sign in (("1", 1.0), ("2", -1.0)):
        x1 = rng.uniform(0, 8, n)
        parts.append(pd.DataFrame({"x1": x1, "x2": sign * 2 * np.sin(x1) + rng.normal(0, sd, n),
                                   "classe": cls}))
    return pd.concat(parts, ignore_index=True)


def _one_spiral(rng, n, cycles, sd):
    """mlbench.1spiral: w = 0, c/n, ...; point (2w+1)/3 (cos 2pi w, sin 2pi w), noise along the normal."""
    w = np.arange(n) * cycles / n
    a = 2 * np.pi * w
    x = np.column_stack([(2 * w + 1) * np.cos(a) / 3, (2 * w + 1) * np.sin(a) / 3])
    if sd > 0:
        e = rng.normal(0, sd, n)
        xs = np.cos(a) - np.pi * (2 * w + 1) * np.sin(a)     # tangent
        ys = np.sin(a) + np.pi * (2 * w + 1) * np.cos(a)
        nrm = np.sqrt(xs ** 2 + ys ** 2)
        x[:, 0] += e * ys / nrm
        x[:, 1] -= e * xs / nrm
    return x


def espirais(rng, n=10_000, cycles=6, sd=0.05):
    """Case 4, mlbench.spirals: half of the indices drawn for class 2, which is class 1's spiral
    rotated by pi."""
    c2 = rng.choice(n, size=n // 2, replace=False)
    is2 = np.zeros(n, bool)
    is2[c2] = True
    X = np.zeros((n, 2))
    X[~is2] = _one_spiral(rng, int((~is2).sum()), cycles, sd)
    X[is2] = -_one_spiral(rng, int(is2.sum()), cycles, sd)
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "classe": np.where(is2, "2", "1")})


def molas(rng, base: pd.DataFrame, R=1.0, h=6.0, sd_rho=0.05):
    """Case 5: each point of the spirals wound on a cylinder: angle kept, radius -> height."""
    r = np.hypot(base["x1"], base["x2"])
    th = np.arctan2(base["x2"], base["x1"])
    rho = R + rng.normal(0, sd_rho, len(base))
    return pd.DataFrame({"x1": rho * np.cos(th), "x2": rho * np.sin(th), "x3": h * r,
                         "classe": base["classe"].to_numpy()})


def generate_all() -> dict[str, pd.DataFrame]:
    """One generator stream per dataset (so adding or changing one does not move the others);
    the springs reuse the spirals' sample, as in the PDF."""
    ss = np.random.SeedSequence(GEN_SEED).spawn(5)
    rng = [np.random.default_rng(s) for s in ss]
    esp = espirais(rng[3])
    return {"sim_gauss_vale": gauss_vale(rng[0]), "sim_gauss_acima": gauss_acima(rng[1]),
            "sim_senoides": senoides(rng[2]), "sim_espirais": esp, "sim_molas": molas(rng[4], esp)}


def build(name: str, raw: pd.DataFrame) -> dict:
    cfg = D.load_config(name)
    feats = [f["name"] for f in cfg["features"]]
    df = raw[feats].astype(float).copy()
    df["y"] = (raw["classe"].astype(str) == str(cfg["favorable_class"])).astype(int)
    errors = D.validate_config(cfg, columns=list(df.columns))
    if errors:
        raise ValueError(f"{name}: " + "; ".join(errors))
    out = D.processed_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "data.parquet", index=False)
    md5 = hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()
    other = sorted(set(raw["classe"].astype(str)) - {str(cfg["favorable_class"])})
    meta = dict(name=name, base=name,
                source=dict(kind="simulated", generator=f"simulation/generate.py:{name}",
                            gen_seed=GEN_SEED, md5=md5),
                classes={"1": str(cfg["favorable_class"]), "0": other[0]},
                class_counts=raw["classe"].astype(str).value_counts().sort_index().to_dict(),
                n_rows=int(len(df)), n_features=len(feats),
                favorable_rate=round(float(df["y"].mean()), 4),
                built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    data = generate_all()
    metas = []
    for name in NAMES:
        if (D.processed_dir(name) / "data.parquet").exists() and not a.force:
            metas.append(json.loads((D.processed_dir(name) / "meta.json").read_text()))
            print(f"{name}: cached")
            continue
        metas.append(build(name, data[name]))
        m = metas[-1]
        print(f"{name}: {m['n_rows']} rows, {m['n_features']} features, "
              f"favorable = {m['classes']['1']} ({m['favorable_rate']:.0%}), md5 {m['source']['md5']}")
    (REPO / "simulation" / "data_manifest.jsonl").write_text(
        "".join(json.dumps(dict(dataset=m["name"], md5=m["source"]["md5"], gen_seed=m["source"]["gen_seed"],
                                n_rows=m["n_rows"], n_features=m["n_features"],
                                favorable_rate=m["favorable_rate"])) + "\n" for m in metas),
        encoding="utf-8")


if __name__ == "__main__":
    main()

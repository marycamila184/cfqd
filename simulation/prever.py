"""Probabilidade da classe favorável para pontos quaisquer (ex.: uma grade para desenhar fronteiras).

    python prever.py --base sim_espirais --seed 0 --modelo nn_tuned --entrada pontos.csv --saida probs.csv

pontos.csv: as mesmas colunas de variáveis de bases/<base>.csv (codificação igual; colunas a mais
são ignoradas). Saída: o CSV de entrada + prob_favoravel + pred (1 = classe favorável).
"""
import argparse, sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))   # o pacote cfqd/ ao lado deste arquivo
import pandas as pd
import yaml
from cfqd.models import SklearnModel, TorchModel

ARQ = {"lr": "logreg_pt.pt", "rf": "trees.pkl", "nn": "mlp.pt", "nn_tuned": "mlp_tuned.pt"}
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--modelo", required=True, choices=list(ARQ))
ap.add_argument("--entrada", required=True); ap.add_argument("--saida", required=True)
a = ap.parse_args()
raiz = AQUI.parent
nomes = [f["name"] for f in yaml.safe_load((raiz / "bases" / f"{a.base}.yaml").read_text())["features"]]
path = raiz / "modelos" / a.base / f"seed{a.seed}" / ARQ[a.modelo]
modelo = TorchModel.load(path) if path.suffix == ".pt" else SklearnModel.load(path)
df = pd.read_csv(a.entrada)
p = modelo.predict_proba(df[nomes].to_numpy(dtype=float))[:, 1]
df["prob_favoravel"], df["pred"] = p, (p >= 0.5).astype(int)
df.to_csv(a.saida, index=False)
print(f"{len(df)} pontos -> {a.saida}")

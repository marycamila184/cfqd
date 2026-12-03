"""Print one Adult person and the counterfactuals each method returns for it, as Markdown tables
in the layout of dice-ml's visualize_as_dataframe(show_only_changes=True): one row per
counterfactual, one column per feature, "-" where the value equals the person's.

The same pipeline as the main run's rule C at k=10: the stored counterfactuals at a budget, the
valid ones, the 10 of lowest DiCE loss, then revert_unneeded (post-hoc cleanup). Counterfactuals
that become identical after cleanup are shown once.

    .venv/bin/python scripts/example_counterfactuals.py SEED INSTANCE_ID [MODEL] [BUDGET]
    .venv/bin/python scripts/example_counterfactuals.py 9 18463        # reports/exemplo_contrafactuais_slide19.md
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from cfqd import datasets as D, models as M  # noqa: E402
from cfqd.evaluation import DiceLoss, revert_unneeded, select_lowest  # noqa: E402
from cfqd.experiment import load_experiment  # noqa: E402
from cfqd.model import CountingModel  # noqa: E402

METHODS = {"dice_genetic_fixed": "Algoritmo genético do DiCE", "random": "Busca aleatória",
           "dice_map_elites": "MAP-Elites", "dice_surprise": "Surprise"}
COLS = {"age": "idade", "workclass": "emprego", "education-num": "escolaridade",
        "marital-status": "estado civil 🔒", "occupation": "ocupação", "relationship": "relação 🔒",
        "race": "raça 🔒", "sex": "sexo 🔒", "capital-gain": "ganho capital",
        "capital-loss": "perda capital", "hours-per-week": "horas/semana",
        "native-country": "país 🔒"}
PT = {"Private": "Privado", "Self-emp-not-inc": "Autônomo", "Self-emp-inc": "Empresário",
      "Federal-gov": "Gov. federal", "Local-gov": "Gov. local", "State-gov": "Gov. estadual",
      "Without-pay": "Sem remuneração", "Married-civ-spouse": "Casado", "Husband": "Marido",
      "White": "Branca", "Male": "Masculino", "United-States": "EUA",
      "Transport-moving": "Transporte", "Sales": "Vendas", "Prof-specialty": "Prof. especializado",
      "Exec-managerial": "Gerência", "Adm-clerical": "Administrativo", "Craft-repair": "Reparos",
      "Tech-support": "Suporte técnico", "Protective-serv": "Segurança",
      "Other-service": "Outros serviços", "Machine-op-inspct": "Operador de máquinas",
      "Farming-fishing": "Agropecuária", "Handlers-cleaners": "Limpeza",
      "Priv-house-serv": "Serviço doméstico", "Armed-Forces": "Forças Armadas"}


def fmt_num(v: float) -> str:
    return f"{int(round(v)):,}".replace(",", ".")


def table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main(seed: int, inst: int, model: str = "rf", budget: int = 10000) -> None:
    exp = load_experiment("configs/experiments/main.yaml")
    cats = json.load(open("data/processed/adult/meta.json"))["categories"]

    def show(v, n):
        return PT.get(cats[n][int(v)], cats[n][int(v)]) if n in cats else fmt_num(v)

    ds = D.load_dataset("adult", seed=seed)
    cm = CountingModel(M.get_model(ds, model, exp["model_params"].get(model)))
    pos = int(np.flatnonzero(ds.idx_test == inst)[0])
    x = ds.X_test[pos]
    names = ds.spec.names
    dl = DiceLoss(ds.X_train, ds.spec)
    p = cm.predict_proba_uncounted(x[None])[0, 1]
    print("## A pessoa\n")
    print(table([[show(v, n) for n, v in zip(names, x)]
                 + [f"**≤ 50K** (P(>50K) = {p:.2f})".replace(".", ",")]],
                [COLS[n] for n in names] + ["renda prevista"]))
    for m, label in METHODS.items():
        r = pd.read_csv(f"results/main/runs/adult__{model}__{m}__seed{seed}.csv")
        r = r[(r.instance_id == inst) & (r.budget == budget)]
        C = r[names].to_numpy(float)
        V = C[cm.predict_uncounted(C) == ds.desired]
        Vk = V[select_lowest(dl(x, V), 10)]
        clean = np.unique(revert_unneeded(cm, x, Vk, ds.desired, ds.spec), axis=0)
        loss = dl(x, clean)
        clean, loss = clean[np.argsort(loss, kind="stable")], np.sort(loss, kind="stable")
        strategies = {tuple(np.flatnonzero(np.abs(c - x) > 1e-9)) for c in clean}
        rows = [[str(i + 1)] + [show(c[j], n) if abs(c[j] - x[j]) > 1e-9 else "-"
                                for j, n in enumerate(names)] + [f"{lo:.3f}".replace(".", ",")]
                for i, (c, lo) in enumerate(zip(clean, loss))]
        print(f"\n## {label}: {len(clean)} contrafactuais distintos, {len(strategies)} "
              f"estratégia{'s' if len(strategies) > 1 else ''}\n")
        print(f"<!-- {m}: {len(C)} devolvidos, {len(V)} válidos, {len(Vk)} pela regra C, "
              f"{len(clean)} distintos depois da limpeza; perda média {loss.mean():.4f} -->\n")
        print(table(rows, ["#"] + [COLS[n] for n in names] + ["perda DiCE"]))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), *(a[2:3] or []), *(int(b) for b in a[3:4]))

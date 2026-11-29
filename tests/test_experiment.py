"""Batch runner: output files, manifest robustness, single-threaded workers."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfqd import datasets as D
from cfqd import models as M
from cfqd.experiment import RunKey, is_done, read_manifest, run_config, write_manifest_jsonl


def test_read_manifest_skips_lines_broken_by_concurrent_appends(tmp_path):
    good = {"key": "a__lr__ga__seed0", "seconds": 1.0, "finished_at": "2026-11-20T22:13:49+00:00"}
    (tmp_path / "manifest.jsonl").write_text(
        json.dumps(good) + "\n" + 'pu", "finished_at": "2026-11-20T22:13:51+00:00"}\n', encoding="utf-8")
    (tmp_path / "manifest").mkdir()
    newer = {"key": "b__lr__ga__seed0", "seconds": 2.0, "finished_at": "2026-11-20T22:14:00+00:00"}
    (tmp_path / "manifest" / "b__lr__ga__seed0.json").write_text(json.dumps(newer), encoding="utf-8")
    recs = read_manifest(tmp_path)
    assert [r["key"] for r in recs] == ["a__lr__ga__seed0", "b__lr__ga__seed0"]
    assert write_manifest_jsonl(tmp_path) == 2
    lines = (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert all(json.loads(line) for line in lines) and len(lines) == 2


def _isolated_data(tmp_path, monkeypatch):
    """Build German Credit from a copy of its raw file and train the model in temporary
    folders, so the test needs no network and never touches the versioned
    data/manifest.jsonl or the repository's data/ and models/."""
    raw = D.DATA_DIR / "raw" / "german_credit"
    shutil.copytree(raw, tmp_path / "data" / "raw" / "german_credit")
    monkeypatch.setattr(D, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(M, "MODELS_DIR", tmp_path / "models")


def test_run_config_writes_one_manifest_file_per_configuration(tmp_path, monkeypatch):
    _isolated_data(tmp_path, monkeypatch)
    out = tmp_path / "results"
    exp = dict(name="t", datasets=["german_credit"], models=["lr"], methods={"random": {}}, seeds=[0],
               budgets=[300], n_instances=1, out=str(out), model_params={})
    key = RunKey("german_credit", "lr", "random", 0)
    entry = run_config(key, exp)
    assert is_done(key, exp)
    assert (out / "manifest" / f"{key.stem}.json").exists()
    assert not list(out.rglob("*.tmp"))
    assert read_manifest(out)[0]["key"] == entry["key"] == key.stem
    assert not (out / "manifest.jsonl").exists()   # only run_grid's main process writes it
    assert (tmp_path / "data" / "manifest.jsonl").exists()   # the build went to the temporary folder


def test_run_config_searches_with_one_thread_per_library(tmp_path, monkeypatch):
    """Workers run in parallel (--jobs 22): BLAS/OpenMP pools of 24 threads each
    oversubscribed the machine ~20x (main run, 28/11). Inside run_config every native
    thread pool must be limited to 1, and the caller's limits restored afterwards."""
    import threadpoolctl
    from cfqd import experiment as E
    _isolated_data(tmp_path, monkeypatch)
    seen = []
    real = E.summarize

    def spy(*a, **k):
        seen.extend(i["num_threads"] for i in threadpoolctl.threadpool_info())
        return real(*a, **k)
    monkeypatch.setattr(E, "summarize", spy)
    exp = dict(name="t", datasets=["german_credit"], models=["lr"], methods={"random": {}}, seeds=[0],
               budgets=[300], n_instances=1, out=str(tmp_path / "results"), model_params={})
    before = [i["num_threads"] for i in threadpoolctl.threadpool_info()]
    run_config(RunKey("german_credit", "lr", "random", 0), exp)
    assert seen and set(seen) == {1}
    assert [i["num_threads"] for i in threadpoolctl.threadpool_info()] == before


def test_run_manifest_records_the_library_versions(tmp_path, monkeypatch):
    """Cached models are pickles tied to the scikit-learn that trained them, and DiCE's
    behaviour depends on dice-ml, numpy and pandas: a run must say which ones it used."""
    from importlib.metadata import version
    _isolated_data(tmp_path, monkeypatch)
    exp = dict(name="t", datasets=["german_credit"], models=["lr"], methods={"random": {}}, seeds=[0],
               budgets=[300], n_instances=1, out=str(tmp_path / "results"), model_params={})
    entry = run_config(RunKey("german_credit", "lr", "random", 0), exp)
    assert entry["versions"] == {"sklearn": version("scikit-learn"), "numpy": version("numpy"),
                                 "pandas": version("pandas"), "dice_ml": version("dice-ml")}
    assert json.loads((tmp_path / "results" / "manifest" / f"{entry['key']}.json").read_text())["versions"] \
        == entry["versions"]

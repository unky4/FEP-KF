"""The general interfaces: own trial tables, any task names, score tables, clinical statistics."""

import numpy as np
import pandas as pd
import pytest
from numpyro import handlers

from conftest import synthetic_trials
from fep_kf.analysis.fit import data_files
from fep_kf.clinical.correlation import partial
from fep_kf.clinical.scores import attach_score, read_score_tables, slug, task_dummies
from fep_kf.data import read_trials
from fep_kf.model.hierarchical import is_group_site, joint_model, task_codes
from fep_kf.stats import partial_spearman


def test_read_trials(tmp_path):
    df = synthetic_trials(n_subjects=4, n_trials=12, n_options=3)
    df[[f"reinforcements_{o + 1}" for o in range(3)]] *= 50.0
    f = tmp_path / "task.csv"
    df.to_csv(f, index=False)
    d = read_trials(f, exclude_ids=["c00"])
    assert d["reinforcements"].shape == (3, 12, 3)
    assert d["reward_scale"] == 50.0 and d["rt_scale"] == 1.0
    assert "c00" not in d["ids"]

    df.loc[0, "group"] = "schizophrenia"
    df.to_csv(f, index=False)
    with pytest.raises(ValueError, match="unknown group labels"):
        read_trials(f)


def test_any_task_names(task_data):
    assert task_codes(["first", "second"]) == {"first": -0.5, "second": 0.5}
    with pytest.raises(ValueError):
        task_codes(["only"])
    data = {"taskA": task_data, "taskB": task_data}
    with handlers.seed(rng_seed=0):
        tr = handlers.trace(joint_model).get_trace(data=data, task_terms=("epistemic_precision",))
    assert "epistemic_precision_b_task" in tr and "value_decay_z_taskB" in tr
    assert is_group_site("value_decay_b_patients") and is_group_site("epistemic_precision_b_task")
    assert not is_group_site("value_decay_z_taskA") and not is_group_site("value_decay_taskA")


def test_data_files(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("x\n")
    assert data_files([f"bandit={f}"]) == {"bandit": str(f.resolve())}
    assert data_files(None) == {}
    for bad in ("bandit", f"={f}", "bandit=missing.csv"):
        with pytest.raises(SystemExit):
            data_files([bad])


def test_score_tables(tmp_path):
    (tmp_path / "ratings.csv").write_text("Task,id,PANSS  positive,P1\nbandit,a,10,3\nbinary,b,12,\n")
    (tmp_path / "ages.csv").write_text("ID,Age\na,40\nb,50\nc,60\n")
    tables = read_score_tables([tmp_path / "ratings.csv", tmp_path / "ages.csv"])
    df = pd.DataFrame({"task": ["bandit", "binary", "binary"], "ID": ["a", "b", "c"]})
    out = attach_score(attach_score(attach_score(df, tables, "PANSS positive"), tables, "P1"), tables, "Age")
    assert list(out["ID"]) == ["a", "b", "c"]  # row order kept
    assert out["PANSS positive"].tolist()[:2] == [10, 12] and np.isnan(out["PANSS positive"].iloc[2])
    assert np.isnan(out["P1"].iloc[1]) and out["Age"].tolist() == [40, 50, 60]  # no task column: any task
    with pytest.raises(ValueError, match="no score table"):
        attach_score(df, tables, "HAMD")
    assert slug("PANSS positive (P)") == "PANSS_positive_P"


def test_partial_with_task_version():
    rng = np.random.default_rng(1)
    n = 40
    df = pd.DataFrame(
        {
            "task": ["bandit"] * 20 + ["binary"] * 20,
            "d": rng.normal(size=n),
            "s": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
    )
    dummies = task_dummies(df)
    assert len(dummies) == 1 and dummies[0].sum() == 20
    expected = partial_spearman(df.d.to_numpy(), df.s.to_numpy(), [df.c.to_numpy(), dummies[0]])
    assert partial(df, "d", "s", ["c"]) == pytest.approx(expected)
    assert task_dummies(df[df.task == "bandit"]) == []

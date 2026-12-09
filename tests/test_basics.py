"""The public API, input errors, and that every plot runs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import edger as ed
from _check import counts, design, load


def test_public_api():
    assert ed.__version__
    assert len(ed.__all__) == len(set(ed.__all__))
    for name in ed.__all__:
        assert callable(getattr(ed, name)), name


@pytest.fixture(scope="module")
def nb():
    d = load("NB1")
    y = ed.normLibSizes(ed.DGEList(counts(d)))
    return y, ed.glmQLFit(y, design(d))


@pytest.mark.parametrize("coef", [-1, 2, 5, [1, -1]])
def test_coef_out_of_range(nb, coef):
    _, fit = nb
    with pytest.raises(IndexError, match="out of range"):
        ed.glmQLFTest(fit, coef=coef)


def test_coef_by_name(nb):
    _, fit = nb
    name = fit["design"].columns[1]
    a = ed.glmQLFTest(fit, coef=1)["table"]
    b = ed.glmQLFTest(fit, coef=name)["table"]
    assert a.equals(b)


def test_subset(nb):
    y, _ = nb
    sub = y[:10, [0, 2]]
    assert sub["counts"].shape == (10, 2)
    assert np.array_equal(sub["counts"].to_numpy(), y["counts"].to_numpy()[:10][:, [0, 2]])


def test_plots_run(nb):
    y, fit = nb
    d = load("DS1")
    ys = ed.DGEList(counts(d), lib_size=np.full(d["in/counts"].shape[1], 1e6),
                    genes=pd.DataFrame({"GeneID": d["in/GeneID"]}))
    ds = ed.diffSplice(ed.glmQLFit(ys, design(d)), geneid="GeneID", verbose=False)
    calls = [lambda: ed.plotMDS(y), lambda: ed.plotMD(ed.glmQLFTest(fit)), lambda: ed.plotQLDisp(fit),
             lambda: ed.plotBCV(ed.estimateDisp(y, fit["design"])), lambda: ed.plotSplice(ds)]
    for call in calls:
        call()
        plt.close("all")

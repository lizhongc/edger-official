"""Release tests of the MCP server (edger.mcp_server): contrast parser, pipeline results, refusals, MCP protocol (if mcp is installed).
No R needed; the R-script comparison is in the development suite."""
import asyncio

import numpy as np
import pandas as pd
import pytest

import edger as ed
from edger import mcp_server as m


@pytest.fixture(autouse=True)
def fresh_session():
    m._ANALYSES.clear()
    yield
    m._ANALYSES.clear()


@pytest.fixture
def data(tmp_path):
    """300 transcripts (3 per gene) x 6 samples, non-integer counts (as from catch* with divide=TRUE)."""
    rng = np.random.default_rng(20261129)
    n = 300
    mu = rng.gamma(2, 50, size=n)[:, None] * np.ones((1, 6))
    mu[:30, 4:] *= 4
    counts = rng.negative_binomial(5, 5 / (5 + mu)) / 1.37
    names = ["s1", "s2", "s3", "s4", "s5", "s6"]
    df = pd.DataFrame(counts, columns=names)
    df.insert(0, "GeneID", [f"G{i // 3}" for i in range(n)])
    df.insert(0, "tx", [f"T{i}" for i in range(n)])
    cfile = tmp_path / "counts.tsv"
    df.to_csv(cfile, sep="\t", index=False)
    sfile = tmp_path / "samples.csv"
    pd.DataFrame({"sample": names, "group": list("AABBCC"), "batch": list("xyxyxy"), "single": names}).to_csv(sfile, index=False)
    return cfile, sfile, tmp_path / "out"


def test_parse_contrast():
    cols = ["A", "B", "C"]
    assert np.array_equal(m.parse_contrast("B - A", cols), [-1, 1, 0])
    assert np.array_equal(m.parse_contrast("(B + C)/2 - A", cols), [-1, 0.5, 0.5])
    assert np.array_equal(m.parse_contrast("2*C - -A", cols), [1, 0, 2])
    assert np.array_equal(m.parse_contrast("C", cols), [0, 0, 1])
    for bad, msg in [("B - D", "not a design column"), ("B*C", "not linear"), ("B/C", "divide only"), ("B - A + 1", "constant"),
                     ("A - A", "zero"), ("(B - A", "parenthes"), ("B ^ 2", "Unexpected")]:
        with pytest.raises(ValueError, match=msg):
            m.parse_contrast(bad, cols)


def test_pipeline_matches_edger(data):
    cfile, sfile, out = data
    s = m.load_counts(str(cfile), str(sfile), "group", str(out), annotation_columns=["GeneID"])
    assert s["samples_per_group"] == {"A": 2, "B": 2, "C": 2} and s["features"] == 300
    f = m.fit_model(s["analysis_id"], "~0+group")
    assert f["design_columns"] == ["A", "B", "C"] and f["residual_df"] == 3
    t = m.test_contrast(s["analysis_id"], "C - A")
    # the same analysis directly with edger
    counts = m._read_counts(cfile, ("GeneID",))[0]       # readr parsing, as the server does
    y = ed.DGEList(counts, group=list("AABBCC"))
    design = ed.modelMatrix("~0+group", pd.DataFrame({"group": list("AABBCC")})).to_numpy(float)
    keep = np.asarray(ed.filterByExpr(y, design=design), bool)
    y = ed.normLibSizes(y.subset(keep, None, keep_lib_sizes=False))
    res = ed.glmQLFTest(ed.glmQLFit(y, design, robust=True), contrast=np.array([-1.0, 0, 1]))
    direct = ed.topTags(res, n=np.inf)["table"]
    got = pd.read_csv(t["table"], index_col=0)
    assert list(got.index) == list(direct.index)
    for c in ["logFC", "logCPM", "F", "PValue", "FDR"]:
        assert np.array_equal(got[c].to_numpy(), direct[c].to_numpy())
    assert t["up"] + t["down"] + t["not_significant"] == keep.sum()
    # the fit keeps the design column names, so the comparison (and the MD plot title) reads as in R
    fit = m._ANALYSES[s["analysis_id"]].fit
    assert ed.glmQLFTest(fit, contrast=np.array([-1.0, 0, 1]))["comparison"] == "-1*A 1*C"
    a = m.test_anova(s["analysis_id"], ["B - A", "C - A"])
    assert a["significant"] >= 0
    d = m.diff_splice(s["analysis_id"], "C - A", "GeneID")
    assert d["genes_tested"] > 0


def test_refusals(data):
    cfile, sfile, out = data
    with pytest.raises(ValueError, match="annotation_columns"):
        m.load_counts(str(cfile), str(sfile), "group", str(out))
    aid = m.load_counts(str(cfile), str(sfile), "group", str(out), annotation_columns=["GeneID"])["analysis_id"]
    with pytest.raises(ValueError, match="no residual degrees"):
        m.fit_model(aid, "~0+single")
    with pytest.raises(ValueError, match="not of full rank"):
        m.fit_model(aid, "~0+group+single")
    with pytest.raises(ValueError, match="fit_model first"):
        m.test_contrast(aid, "B - A")
    m.fit_model(aid, "~0+group")
    with pytest.raises(ValueError, match="not a design column"):
        m.test_contrast(aid, "groupB - groupA")
    with pytest.raises(ValueError, match="No analysis"):
        m.describe_data("zzz")
    with pytest.raises(ValueError, match="not in the sample table"):
        m.load_counts(str(cfile), str(sfile), "group", str(out), sample_column="batch", annotation_columns=["GeneID"])


def test_mcp_protocol(data):
    pytest.importorskip("mcp")
    cfile, sfile, out = data
    srv = m.build_server()

    async def go():
        names = {t.name for t in await srv.list_tools()}
        assert names == {f.__name__ for f in m.TOOLS}
        r = await srv.call_tool("load_counts", {"counts_file": str(cfile), "samples_file": str(sfile),
                                                "group_column": "group", "output_dir": str(out),
                                                "annotation_columns": ["GeneID"]})
        assert not r.is_error and '"analysis_id": "a1"' in r.content[0].text
    asyncio.run(go())


def test_mcp_refusal_reason(data):
    """A refused call reaches the client with edger's explanation, not only 'Error executing tool'."""
    pytest.importorskip("mcp")
    cfile, sfile, out = data
    srv = m.build_server()

    from mcp.server.mcpserver.exceptions import ToolError   # sent to the client as is_error with this message

    async def go():
        with pytest.raises(ToolError, match="No analysis 'zzz'"):
            await srv.call_tool("describe_data", {"analysis_id": "zzz"})
        await srv.call_tool("load_counts", {"counts_file": str(cfile), "samples_file": str(sfile), "group_column": "group",
                                            "output_dir": str(out), "annotation_columns": ["GeneID"]})
        with pytest.raises(ToolError, match="not of full rank"):
            await srv.call_tool("fit_model", {"analysis_id": "a1", "formula": "~0+group+single"})
    asyncio.run(go())

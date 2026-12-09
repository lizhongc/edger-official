"""MCP server for edger: the recommended edgeR quasi-likelihood pipeline as tools for AI assistants.

The Model Context Protocol (MCP) lets an AI assistant call functions on the user's computer. This module exposes a small,
opinionated set of tools that run the edgeR pipeline the edgeR authors recommend, in the recommended order:

    load_counts / load_quantifications  ->  describe_data  ->  fit_model  ->  test_contrast / test_anova / diff_splice
    ->  export_r_script

The assistant supplies what only the user can decide (the data, the design formula and the comparisons). The server makes the
statistical choices edgeR's documentation makes: genes are filtered with ``filterByExpr`` using the design, TMM normalization,
``glmQLFit`` with ``robust=True`` and edgeR 4's QL method, quasi-likelihood F-tests, and Benjamini-Hochberg FDR at 0.05.
Designs without residual degrees of freedom or not of full rank are refused. Every analysis can be exported as the
equivalent edgeR R script, which reproduces the same results.

Run as ``edger-mcp`` (stdio transport). Requires the optional dependency ``mcp`` (``pip install 'edger-official[mcp]'``).
The tool functions are plain Python functions and can also be called directly.
"""
from __future__ import annotations

import contextlib
import csv
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import edger as ed
from edger import _C

FDR = 0.05
TOP = 10

INSTRUCTIONS = """\
edger runs edgeR's recommended quasi-likelihood (QL) pipeline for differential expression of RNA-seq counts, with
results bitwise identical to edgeR in R. Use the tools in this order:
1. load_counts (a count matrix and a sample table) or load_quantifications (Salmon, kallisto, RSEM or oarfish output and a
   sample table). Ask the user which column of the sample table defines the experimental groups.
2. describe_data, and check the groups and replicates with the user.
3. fit_model with an R-style design formula on the sample table columns. For comparisons between groups use '~0+group';
   to adjust for a batch or blocking factor (e.g. patient in a paired design) use '~0+group+batch'. The QL pipeline needs
   biological replicates; designs without residual degrees of freedom are refused.
4. test_contrast for each comparison the user asks for, written as a difference of design columns (e.g. 'treated - control'),
   optionally with a fold-change threshold; test_anova for 'any difference among several groups'; diff_splice for
   differential transcript usage with transcript-level data.
5. export_r_script, so that the user can rerun the analysis in R.
Report the numbers of up- and down-regulated genes at FDR 0.05 and the output file paths; do not over-interpret the top
genes, and do not invent results that the tools did not return.
"""


@dataclass
class Analysis:
    id: str
    out_dir: Path
    samples: pd.DataFrame
    group_column: str
    y: object
    source: str
    r: list = field(default_factory=list)           # lines of the equivalent edgeR R script
    formula: str | None = None
    design: pd.DataFrame | None = None
    fit: object | None = None
    tests: dict = field(default_factory=dict)


_ANALYSES: dict[str, Analysis] = {}


def _get(analysis_id: str) -> Analysis:
    if analysis_id not in _ANALYSES:
        raise ValueError(f"No analysis '{analysis_id}'. Known analyses: {sorted(_ANALYSES) or 'none'}. "
                         "Start with load_counts or load_quantifications.")
    return _ANALYSES[analysis_id]


def _new_id(prefix="a"):
    i = len(_ANALYSES) + 1
    while f"{prefix}{i}" in _ANALYSES:
        i += 1
    return f"{prefix}{i}"


def _quiet(fn):
    """Run a tool with stdout sent to stderr: on the stdio transport, stdout carries the MCP protocol.

    A refusal (ValueError) is re-raised as mcp's ToolError, so that its explanation reaches the client; the mcp
    server withholds the message of any other exception."""
    def wrapper(*args, **kwargs):
        with contextlib.redirect_stdout(sys.stderr):
            try:
                return fn(*args, **kwargs)
            except ValueError as e:
                from mcp.server.mcpserver.exceptions import ToolError
                raise ToolError(str(e)) from e
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    wrapper.__annotations__ = fn.__annotations__
    wrapper.__wrapped__ = fn
    return wrapper


def _sep(path: Path) -> str:
    return "," if path.suffix.lower() == ".csv" else "\t"


def _read_table(path: Path, index_col=None) -> pd.DataFrame:
    if not path.exists():
        raise ValueError(f"File not found: {path}")
    return pd.read_csv(path, sep=_sep(path), index_col=index_col)


def _read_counts(path: Path, annotation_columns=()) -> tuple:
    """Read a count matrix (first column feature IDs) parsing numbers exactly as readr does in R, so that the exported R
    script, which reads the same file with readr, gets bitwise-identical counts (R's read.csv is not correctly rounded)."""
    if not path.exists():
        raise ValueError(f"File not found: {path}")
    with open(path, newline="") as fh:
        rows = [[f.strip() for f in r] for r in csv.reader(fh, delimiter=_sep(path)) if r]
    header, body = rows[0], rows[1:]
    if any(len(r) != len(header) for r in body):
        raise ValueError(f"Rows of {path.name} have different numbers of fields; is the delimiter right?")
    missing = [c for c in annotation_columns if c not in header[1:]]
    if missing:
        raise ValueError(f"Annotation column(s) {missing} not in {path.name}; its columns are {header}.")
    cols, ann = {}, {}
    for k in range(1, len(header)):
        if header[k] in annotation_columns:
            ann[header[k]] = [r[k] for r in body]
            continue
        vals = _C.r_parse_dbl([r[k] for r in body])
        if np.isnan(vals).any():
            bad = [r[k] for r, v in zip(body, vals) if np.isnan(v)][:3]
            raise ValueError(f"Non-numeric or missing values in column '{header[k]}' of {path.name}, e.g. {bad}. If this column "
                             "holds feature annotation (e.g. gene IDs), list it in annotation_columns.")
        cols[header[k]] = vals
    idx = pd.Index([r[0] for r in body], name=header[0])
    return pd.DataFrame(cols, index=idx), (pd.DataFrame(ann, index=idx) if ann else None), header


def _r_read_counts(path: Path, header: list, annotation_columns=()) -> list:
    delim = '","' if _sep(path) == "," else '"\\t"'     # R literals
    types = "c" + "".join("c" if h in annotation_columns else "d" for h in header[1:])
    lines = [f"tab <- readr::read_delim({_r_str(path)}, delim={delim}, col_types={_r_str(types)}, progress=FALSE)"]
    if annotation_columns:
        ac = "c(" + ", ".join(_r_str(c) for c in annotation_columns) + ")"
        lines += [f"genes <- as.data.frame(tab[, {ac}]); rownames(genes) <- tab[[1]]",
                  f"counts <- as.matrix(tab[, setdiff(names(tab)[-1], {ac})]); rownames(counts) <- tab[[1]]"]
    else:
        lines += ["counts <- as.matrix(tab[, -1]); rownames(counts) <- tab[[1]]"]
    return lines


def _r_str(x) -> str:
    return '"' + str(x).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _r_read(path: Path, var: str, row_names: bool) -> str:
    fn = "read.csv" if _sep(path) == "," else "read.delim"
    rn = ", row.names=1" if row_names else ""
    return f"{var} <- {fn}({_r_str(path)}{rn}, check.names=FALSE)"


def _match_samples(samples: pd.DataFrame, sample_column: str | None, group_column: str, names: list[str]) -> pd.DataFrame:
    key = sample_column or samples.columns[0]
    if key not in samples.columns:
        raise ValueError(f"Sample table has no column '{key}'. Columns: {list(samples.columns)}")
    if group_column not in samples.columns:
        raise ValueError(f"Sample table has no column '{group_column}'. Columns: {list(samples.columns)}")
    s = samples.astype({key: str}).set_index(key, drop=False)
    missing = [n for n in names if n not in s.index]
    if missing:
        raise ValueError(f"Samples in the data but not in the sample table's column '{key}': {missing[:10]}"
                         f"{' ...' if len(missing) > 10 else ''}")
    if s.index.duplicated().any():
        raise ValueError(f"Duplicated sample names in column '{key}' of the sample table.")
    return s.loc[names]


def _summary(a: Analysis) -> dict:
    counts = a.y["counts"]
    lib = a.y["samples"]["lib.size"].to_numpy()
    groups = a.samples[a.group_column].astype(str).value_counts(sort=False).to_dict()
    warnings = []
    if min(groups.values()) < 2:
        single = [g for g, n in groups.items() if n < 2]
        warnings.append(f"Groups without replicates: {single}. Comparisons involving them have no biological replication.")
    if lib.min() < 0.1 * np.median(lib):
        warnings.append("Some library sizes are less than 10% of the median; check those samples.")
    return {"analysis_id": a.id, "source": a.source, "features": int(counts.shape[0]), "samples": int(counts.shape[1]),
            "samples_per_group": {str(k): int(v) for k, v in groups.items()},
            "library_size_range": [float(lib.min()), float(lib.max())],
            "sample_table_columns": list(a.samples.columns), "output_dir": str(a.out_dir), "warnings": warnings}


# ---------------------------------------------------------------------------------------------------------------- tools
def load_counts(counts_file: str, samples_file: str, group_column: str, output_dir: str,
                sample_column: str | None = None, annotation_columns: list[str] | None = None) -> dict:
    """Load a count matrix and a sample table, and start a new analysis.

    counts_file: CSV or tab-delimited file, one row per gene and one column per sample; the first column holds the gene IDs.
    samples_file: CSV or tab-delimited sample table, one row per sample.
    group_column: column of the sample table that defines the experimental groups.
    output_dir: folder for the result tables, plots and R script (created if needed).
    sample_column: column of the sample table holding the sample names used in the count matrix (default: its first column).
    annotation_columns: columns of the count file that hold feature annotation rather than counts, e.g. ['GeneID', 'Symbol']
      (needed by diff_splice to group transcripts or exons into genes).
    Returns the analysis id and a summary of the data.
    """
    cpath, spath = Path(counts_file).expanduser().resolve(), Path(samples_file).expanduser().resolve()
    counts, genes, header = _read_counts(cpath, tuple(annotation_columns or ()))
    if (counts.to_numpy() < 0).any():
        raise ValueError("The count matrix must not contain negative values.")
    samples = _match_samples(_read_table(spath), sample_column, group_column, list(counts.columns))
    group = samples[group_column].astype(str).tolist()
    y = ed.DGEList(counts, group=group, genes=genes)
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    a = Analysis(_new_id(), out, samples, group_column, y, f"count matrix {cpath.name}")
    key = sample_column or samples.columns[0]
    a.r += ["library(edgeR)", "", "# data"] + _r_read_counts(cpath, header, tuple(annotation_columns or ())) + [
            _r_read(spath, "samples", False),
            f"rownames(samples) <- samples[[{_r_str(key)}]]", "samples <- samples[colnames(counts), , drop=FALSE]",
            f"y <- DGEList(counts, group=samples[[{_r_str(group_column)}]]"
            + (", genes=genes)" if genes is not None else ")")]
    _ANALYSES[a.id] = a
    return _summary(a)


_CATCH = {("salmon", "transcript"): ("catchSalmon", "catchSalmon"), ("salmon", "gene"): ("catchSalmonGene", "catchSalmonGene"),
          ("kallisto", "transcript"): ("catchKallisto", "catchKallisto"), ("kallisto", "gene"): ("catchKallistoGene", "catchKallistoGene"),
          ("rsem", "transcript"): ("catchRSEM", "catchRSEM"),
          ("oarfish", "transcript"): ("catchOarfish", "catchOarfish"), ("oarfish", "gene"): ("catchOarfishGene", "catchOarfishGene")}


def load_quantifications(quantifier: str, directory: str, samples_file: str, group_column: str, output_dir: str,
                         level: str = "transcript", sample_column: str | None = None) -> dict:
    """Load transcript quantifications from Salmon, kallisto, RSEM or oarfish, and start a new analysis.

    The counts are divided by the read-to-transcript ambiguity of each transcript, estimated from the bootstrap or Gibbs
    samples (edgeR's catch* functions), so that they can be analysed as ordinary counts.
    quantifier: 'salmon', 'kallisto', 'rsem' or 'oarfish'.
    directory: folder containing one output folder (or file prefix) per sample; every sample found is read.
    samples_file: CSV or tab-delimited sample table, one row per sample, with the sample names as found in `directory`.
    group_column: column of the sample table that defines the experimental groups.
    output_dir: folder for the result tables, plots and R script.
    level: 'transcript' (for differential transcript expression or usage) or 'gene' (transcripts summed to genes; needs
      Gencode-style transcript names).
    sample_column: column of the sample table holding the sample names (default: its first column).
    """
    q, level = quantifier.lower(), level.lower()
    if (q, level) not in _CATCH:
        raise ValueError(f"Unsupported quantifier/level '{quantifier}'/'{level}'. Options: "
                         + ", ".join(f"{a}/{b}" for a, b in _CATCH))
    pyfn, rfn = _CATCH[(q, level)]
    d = Path(directory).expanduser().resolve()
    if not d.is_dir():
        raise ValueError(f"Not a folder: {d}")
    y = getattr(ed, pyfn)(parent_dir=str(d), verbose=False)
    names = [str(c) for c in y["counts"].columns]
    spath = Path(samples_file).expanduser().resolve()
    samples = _match_samples(_read_table(spath), sample_column, group_column, names)
    y["samples"]["group"] = pd.Categorical(samples[group_column].astype(str).tolist())
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    a = Analysis(_new_id(), out, samples, group_column, y, f"{quantifier} {level}-level output in {d.name}")
    key = sample_column or samples.columns[0]
    a.r += ["library(edgeR)", "", "# data", f"y <- {rfn}(parent.dir={_r_str(d)}, verbose=FALSE)", _r_read(spath, "samples", False),
            f"rownames(samples) <- samples[[{_r_str(key)}]]", "samples <- samples[colnames(y), , drop=FALSE]",
            f"y$samples$group <- factor(samples[[{_r_str(group_column)}]])"]
    _ANALYSES[a.id] = a
    return _summary(a)


def describe_data(analysis_id: str) -> dict:
    """Summarize an analysis: samples per group, library sizes, sample table columns, and the model and tests so far."""
    a = _get(analysis_id)
    s = _summary(a)
    s["sample_table"] = a.samples.astype(str).to_dict(orient="records")[:50]
    if a.design is not None:
        s["formula"], s["design_columns"] = a.formula, list(a.design.columns)
        s["genes_kept"] = int(a.fit["counts"].shape[0])
    s["tests"] = list(a.tests)
    return s


def _dependent_columns(X: np.ndarray, names: list[str]) -> list[str]:
    dep, cur = [], np.empty((X.shape[0], 0))
    for j in range(X.shape[1]):
        trial = np.column_stack([cur, X[:, j]])
        if np.linalg.matrix_rank(trial) > cur.shape[1]:
            cur = trial
        else:
            dep.append(names[j])
    return dep


def _save_plot(path: Path, draw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    draw(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def fit_model(analysis_id: str, formula: str, nthreads: int = 1) -> dict:
    """Fit edgeR's quasi-likelihood model, following the recommended pipeline.

    formula: R-style design formula on the sample table columns, e.g. '~0+group' (one coefficient per group, convenient for
      comparisons between groups) or '~0+group+batch' (adjusting for batch, or for patient in a paired design).
    nthreads: number of threads for the genewise computations (results do not depend on it).
    Steps: design matrix; checks that it is of full rank and leaves residual degrees of freedom; filterByExpr with the design;
    TMM normalization (normLibSizes); glmQLFit with robust empirical Bayes (edgeR 4 QL method). Saves an MDS plot and a QL
    dispersion plot. Returns the design column names (to use in contrasts), the number of genes kept and diagnostics.
    """
    a = _get(analysis_id)
    data = a.samples.copy()
    design = ed.modelMatrix(formula, data)
    names = [str(c) for c in design.columns]
    if len(set(names)) != len(names):
        raise ValueError(f"Design column names are not unique ({names}); give the factors' levels distinct names.")
    bad = [n for n in names if not re.fullmatch(r"[A-Za-z.][A-Za-z0-9._]*", n)]
    if bad:
        raise ValueError(f"Design column names {bad} are not valid R names (letters, digits, '.' and '_', not starting with a "
                         "digit); rename those levels in the sample table.")
    X = design.to_numpy(dtype=float)
    dep = _dependent_columns(X, names)
    if dep:
        raise ValueError(f"The design is not of full rank: column(s) {dep} are combinations of other columns (for example, a "
                         "batch completely confounded with the groups). Remove or merge the confounded factor.")
    resid_df = X.shape[0] - X.shape[1]
    if resid_df < 1:
        raise ValueError(f"The design has {X.shape[1]} coefficients for {X.shape[0]} samples and so no residual degrees of "
                         "freedom. edgeR's QL pipeline needs biological replicates; use a simpler design or more samples.")
    design = pd.DataFrame(X, columns=names, index=a.samples.index)   # with column names, as in R: they label the tests
    keep = np.asarray(ed.filterByExpr(a.y, design=design), dtype=bool)
    y = a.y.subset(keep, None, keep_lib_sizes=False)
    y = ed.normLibSizes(y)
    fit = ed.glmQLFit(y, design, robust=True, nthreads=int(nthreads))
    a.formula, a.design, a.fit, a.tests = formula, design, fit, {}
    labels = [str(s) for s in a.samples.index]
    plots = {"mds": _save_plot(a.out_dir / f"{a.id}_MDS.png", lambda ax: ed.plotMDS(y, labels=labels, ax=ax)),
             "ql_dispersion": _save_plot(a.out_dir / f"{a.id}_QLDisp.png", lambda ax: ed.plotQLDisp(fit, ax=ax))}
    design_file = a.out_dir / f"{a.id}_design.tsv"
    a.design.to_csv(design_file, sep="\t", index=False)
    if "# model" in a.r:                      # refitting replaces the model and drops the earlier tests
        a.r = a.r[: a.r.index("# model") - 1]
    a.r += ["", "# model", f"# design formula (edger): {formula}",
            f"design <- as.matrix(read.delim({_r_str(design_file)}, check.names=FALSE))",
            "keep <- filterByExpr(y, design=design)", "y <- y[keep, , keep.lib.sizes=FALSE]", "y <- normLibSizes(y)",
            "fit <- glmQLFit(y, design, robust=TRUE)"]
    df_prior = np.asarray(fit["df.prior"], dtype=float)
    nf = y["samples"]["norm.factors"].to_numpy()
    return {"analysis_id": a.id, "formula": formula, "design_columns": names, "residual_df": int(resid_df),
            "genes_kept": int(keep.sum()), "genes_total": int(keep.size),
            "norm_factor_range": [float(nf.min()), float(nf.max())],
            "prior_df_median": float(np.median(df_prior)), "plots": plots,
            "next": "test_contrast with a contrast of the design columns, e.g. "
                    f"'{names[1]} - {names[0]}'" if len(names) > 1 else "test_contrast"}


# ---- contrasts: a small linear-expression parser (no eval)
_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)|([A-Za-z.][A-Za-z0-9._]*)|(.))")


def parse_contrast(expr: str, columns: list[str]) -> np.ndarray:
    """Turn a makeContrasts-style expression ('B - A', '(B1+B2)/2 - A') into a contrast vector over `columns`."""
    toks = []
    for num, name, op in _TOKEN.findall(expr):
        if num:
            toks.append(("num", float(num)))
        elif name:
            if name not in columns:
                raise ValueError(f"'{name}' is not a design column. Design columns: {columns}")
            toks.append(("name", name))
        elif op.strip():
            if op not in "+-*/()":
                raise ValueError(f"Unexpected character '{op}' in contrast '{expr}'.")
            toks.append(("op", op))
    pos = [0]
    n = len(columns)

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else ("end", None)

    def take():
        t = peek(); pos[0] += 1; return t

    def factor():          # returns (vector, constant)
        t = take()
        if t == ("op", "("):
            v = expr_()
            if take() != ("op", ")"):
                raise ValueError(f"Unbalanced parentheses in contrast '{expr}'.")
            return v
        if t in (("op", "-"), ("op", "+")):
            v, c = factor()
            return (-v, -c) if t[1] == "-" else (v, c)
        if t[0] == "num":
            return np.zeros(n), t[1]
        if t[0] == "name":
            v = np.zeros(n); v[columns.index(t[1])] = 1.0
            return v, 0.0
        raise ValueError(f"Cannot parse contrast '{expr}'.")

    def term():
        v, c = factor()
        while peek() in (("op", "*"), ("op", "/")):
            op = take()[1]
            w, d = factor()
            if op == "*":
                if v.any() and w.any():
                    raise ValueError(f"Contrast '{expr}' is not linear in the coefficients.")
                v, c = (v * d, c * d) if v.any() else (w * c, c * d) if w.any() else (v, c * d)
            else:
                if w.any() or d == 0:
                    raise ValueError(f"Contrast '{expr}': divide only by a non-zero number.")
                v, c = v / d, c / d
        return v, c

    def expr_():
        v, c = term()
        while peek() in (("op", "+"), ("op", "-")):
            op = take()[1]
            w, d = term()
            v, c = (v + w, c + d) if op == "+" else (v - w, c - d)
        return v, c

    v, c = expr_()
    if peek()[0] != "end":
        raise ValueError(f"Cannot parse contrast '{expr}'.")
    if c != 0:
        raise ValueError(f"Contrast '{expr}' contains a constant term.")
    if not v.any():
        raise ValueError(f"Contrast '{expr}' is zero.")
    return v


def _need_fit(a: Analysis):
    if a.fit is None:
        raise ValueError("No model fitted yet; call fit_model first.")


def _test_name(a: Analysis, name: str | None, default: str) -> str:
    base = re.sub(r"\s*-\s*", "_vs_", name or default) if not name else name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_") or "test"
    nm, i = base, 2
    while nm in a.tests:
        nm, i = f"{base}_{i}", i + 1
    return nm


def _r_vec(v: np.ndarray, names: list[str]) -> str:
    return "c(" + ", ".join(f"{_r_str(nm)}={repr(float(x))}" for nm, x in zip(names, v)) + ")"


def _records(tab: pd.DataFrame, k: int) -> list[dict]:
    t = tab.head(k).copy()
    t.insert(0, "feature", t.index.astype(str))
    keep = [c for c in t.columns if c in ("feature", "logFC", "logCPM", "F", "PValue", "FDR", "NExons", "P.Value")
            or c.lower() in ("symbol", "gene_name", "genename", "gene")]
    return t[keep].replace({np.nan: None}).to_dict(orient="records")


def _write_r_table_helper(a: Analysis):
    if "write_full <- " not in "\n".join(a.r):
        a.r += ["", "# full-precision tables (same values as written by edger)",
                "write_full <- function(tab, file) {", "  num <- vapply(tab, is.double, NA)",
                "  tab[num] <- lapply(tab[num], function(x) ifelse(is.na(x), \"NA\", sprintf(\"%.17g\", x)))",
                "  write.csv(tab, file, quote=FALSE)", "}"]


def test_contrast(analysis_id: str, contrast: str, fold_change: float = 1.0, name: str | None = None) -> dict:
    """Test one comparison with the quasi-likelihood F-test (glmQLFTest).

    contrast: a design column name or a linear combination of design columns, as in edgeR's makeContrasts, e.g.
      'treated - control' or '(drugA + drugB)/2 - control'. Positive log-fold changes mean higher in the first-named terms.
    fold_change: 1 (default) tests for any change; a value above 1 (e.g. 1.5) tests whether the absolute fold change
      exceeds that threshold (edgeR's glmQLFTest fc argument), which ranks biologically larger changes first.
    name: short name for the result files (default: from the contrast).
    Returns the numbers of up- and down-regulated genes at FDR 0.05, the top genes, and the paths of the full result table
    and an MD plot.
    """
    a = _get(analysis_id); _need_fit(a)
    cols = list(a.design.columns)
    v = parse_contrast(contrast, cols)
    if fold_change < 1:
        raise ValueError("fold_change must be at least 1.")
    res = ed.glmQLFTest(a.fit, contrast=v, fc=float(fold_change))
    summ = ed.decideTests(res).summary()
    counts = {k: int(summ.loc[k].iloc[0]) for k in ("Down", "NotSig", "Up")}
    tab = ed.topTags(res, n=math.inf)["table"]
    nm = _test_name(a, name, contrast + (f" fc{fold_change:g}" if fold_change != 1 else ""))
    table_file = a.out_dir / f"{a.id}_{nm}.csv"
    tab.to_csv(table_file)
    plot = _save_plot(a.out_dir / f"{a.id}_{nm}_MD.png", lambda ax: ed.plotMD(res, ax=ax))
    a.tests[nm] = {"contrast": contrast, "vector": v, "fold_change": fold_change, "table": str(table_file)}
    _write_r_table_helper(a)
    fc_arg = f", fc={repr(float(fold_change))}" if fold_change != 1 else ""
    a.r += ["", f"# test: {nm}  ({contrast})", f"res <- glmQLFTest(fit, contrast={_r_vec(v, cols)}{fc_arg})",
            "print(summary(decideTests(res)))", f"write_full(topTags(res, n=Inf)$table, {_r_str(a.out_dir / (a.id + '_' + nm + '_R.csv'))})"]
    return {"analysis_id": a.id, "test": nm, "contrast": contrast, "contrast_vector": dict(zip(cols, map(float, v))),
            "fold_change_threshold": fold_change, "FDR": FDR, "up": counts["Up"], "down": counts["Down"],
            "not_significant": counts["NotSig"], "top_genes": _records(tab, TOP), "table": str(table_file), "md_plot": plot}


def test_anova(analysis_id: str, contrasts: list[str], name: str | None = None) -> dict:
    """Test several comparisons jointly (an ANOVA-like QL F-test), e.g. for any difference among three or more groups.

    contrasts: two or more contrasts of design columns, e.g. ['B - A', 'C - A'] tests whether A, B and C differ at all.
    Returns the number of genes significant at FDR 0.05, the top genes, and the path of the full result table.
    """
    a = _get(analysis_id); _need_fit(a)
    if len(contrasts) < 2:
        raise ValueError("Give at least two contrasts; for one contrast use test_contrast.")
    cols = list(a.design.columns)
    M = np.column_stack([parse_contrast(c, cols) for c in contrasts])
    if np.linalg.matrix_rank(M) < M.shape[1]:
        raise ValueError("The contrasts are linearly dependent; remove the redundant ones.")
    res = ed.glmQLFTest(a.fit, contrast=M)
    tab = ed.topTags(res, n=math.inf)["table"]
    nm = _test_name(a, name, "anova")
    table_file = a.out_dir / f"{a.id}_{nm}.csv"
    tab.to_csv(table_file)
    a.tests[nm] = {"contrasts": contrasts, "table": str(table_file)}
    _write_r_table_helper(a)
    a.r += ["", f"# test: {nm}  ({'; '.join(contrasts)})",
            "res <- glmQLFTest(fit, contrast=cbind(" + ", ".join(_r_vec(M[:, j], cols) for j in range(M.shape[1])) + "))",
            f"write_full(topTags(res, n=Inf)$table, {_r_str(a.out_dir / (a.id + '_' + nm + '_R.csv'))})"]
    return {"analysis_id": a.id, "test": nm, "contrasts": contrasts, "FDR": FDR,
            "significant": int((tab["FDR"] < FDR).sum()), "top_genes": _records(tab, TOP), "table": str(table_file)}


def diff_splice(analysis_id: str, contrast: str, gene_id_column: str, name: str | None = None) -> dict:
    """Test for differential transcript (or exon) usage within genes (diffSplice), for transcript-level data.

    contrast: comparison of design columns, as for test_contrast.
    gene_id_column: column of the feature annotation that gives each transcript's gene (e.g. 'GeneID' from Gencode names).
    Gene-level results use Simes' method (topSplice test='simes'). Returns the number of genes with differential usage at
    FDR 0.05, the top genes and the path of the full gene-level table.
    """
    a = _get(analysis_id); _need_fit(a)
    genes = a.fit.get("genes") if hasattr(a.fit, "get") else None
    if genes is None or gene_id_column not in genes.columns:
        avail = list(genes.columns) if genes is not None else []
        raise ValueError(f"No feature annotation column '{gene_id_column}'. Available: {avail}")
    cols = list(a.design.columns)
    v = parse_contrast(contrast, cols)
    ds = ed.diffSplice(a.fit, contrast=v, geneid=gene_id_column, verbose=False)
    tab = ed.topSplice(ds, test="simes", number=math.inf)
    nm = _test_name(a, name, "DTU_" + contrast)
    table_file = a.out_dir / f"{a.id}_{nm}.csv"
    tab.to_csv(table_file)
    a.tests[nm] = {"contrast": contrast, "vector": v, "table": str(table_file), "diffSplice": True}
    _write_r_table_helper(a)
    a.r += ["", f"# differential usage: {nm}  ({contrast})",
            f"ds <- diffSplice(fit, contrast={_r_vec(v, cols)}, geneid={_r_str(gene_id_column)}, verbose=FALSE)",
            f"write_full(topSplice(ds, test=\"simes\", number=Inf), {_r_str(a.out_dir / (a.id + '_' + nm + '_R.csv'))})"]
    fdr = tab["FDR"].to_numpy(dtype=float)
    return {"analysis_id": a.id, "test": nm, "contrast": contrast, "FDR": FDR, "genes_tested": int(len(tab)),
            "genes_significant": int((fdr < FDR).sum()), "top_genes": _records(tab, TOP), "table": str(table_file)}


def export_r_script(analysis_id: str) -> dict:
    """Write the edgeR R script that reproduces this analysis (same steps, same design and contrasts).

    Running it in R with the edgeR version that edger reproduces gives the same results; it writes its tables next to
    edger's, with '_R' added to the file names.
    """
    a = _get(analysis_id)
    path = a.out_dir / f"{a.id}_edgeR.R"
    head = [f"# edgeR script generated by edger {ed.__version__} (MCP server), analysis {a.id}",
            f"# data: {a.source}", ""]
    path.write_text("\n".join(head + a.r) + "\n")
    return {"analysis_id": a.id, "r_script": str(path)}


def list_analyses() -> dict:
    """List the analyses in this session, with their data source, model and tests."""
    return {"analyses": [{"analysis_id": a.id, "source": a.source, "formula": a.formula, "tests": list(a.tests)}
                         for a in _ANALYSES.values()]}


TOOLS = [load_counts, load_quantifications, describe_data, fit_model, test_contrast, test_anova, diff_splice,
         export_r_script, list_analyses]


def build_server():
    """Build the MCP server with the edger tools (requires the 'mcp' package)."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as e:  # pragma: no cover
        raise ImportError("The edger MCP server needs the 'mcp' package: pip install 'edger-official[mcp]'") from e
    server = MCPServer(name="edger", instructions=INSTRUCTIONS, version=ed.__version__)
    for fn in TOOLS:
        server.add_tool(_quiet(fn), name=fn.__name__, description=fn.__doc__)
    return server


def main():  # pragma: no cover
    """Entry point of the ``edger-mcp`` command (stdio transport)."""
    build_server().run("stdio")


if __name__ == "__main__":  # pragma: no cover
    main()

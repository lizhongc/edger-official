# edger

> This repository is a personal clone of the official edger repository,
> [SmythLab/edger-official](https://github.com/SmythLab/edger-official), used for maintenance.
> Please report issues and send pull requests to
> [SmythLab/edger-official](https://github.com/SmythLab/edger-official/issues), not here.

The edgeR v4 quasi-likelihood pipelines for Python, running edgeR's own C code.

edger brings [edgeR](https://bioconductor.org/packages/edgeR/) 5.0.0, the current Bioconductor release
(Bioconductor 3.24), to Python for differential analysis of sequencing data. All numerical work runs in edgeR's compiled C/Fortran code, taken verbatim
from upstream, so the results are R's: on Linux x86_64 every result is bitwise identical to edgeR, and on
other platforms it agrees to the last few bits. The
[comparison page](https://lizhongc.github.io/edger-official/comparison/GSE60450-R-vs-edger.html) runs a full
RNA-seq analysis in R and in edger and compares every object, value by value.

edger is the official Python port of edgeR, maintained by the edgeR authors; each version reproduces a stated
edgeR version.

## Installation

```sh
pip install edger-official
pip install 'edger-official[kallisto,oarfish]'   # also read kallisto and oarfish output
```

The package is installed as `edger-official` and imported as `edger`. (The PyPI project called `edger` is
unrelated.)

edger needs Python 3.13 or later and runs on Linux and macOS. To build from source, see the
[guide](https://github.com/lizhongc/edger-official/blob/main/docs/guide.md#building-from-source).

## Quick start

```python
import edger as ed

y = ed.DGEList(counts, group=group, genes=genes)
keep = ed.filterByExpr(y)
y = y.subset(keep, None, keep_lib_sizes=False)
y = ed.normLibSizes(y)
design = ed.modelMatrix("~ group", y.samples)
fit = ed.glmQLFit(y, design, robust=True)
res = ed.glmQLFTest(fit, coef=1)
ed.topTags(res)
```

Every function has a help page: `help(ed.glmQLFit)`, or `ed.glmQLFit?` in Jupyter.

## Features

- **NB quasi-likelihood** (`glmQLFit`, `glmQLFTest`): differential expression.
- **Binomial quasi-likelihood** (`PCList`, `binQLFit`, `binQLFTest`): differential proportions, e.g. methylation.
- **diffSplice** (`diffSplice`, `topSplice`): differential exon or transcript usage.
- **Quantifier readers** (`catchSalmon`, `catchKallisto`, `catchRSEM`, `catchOarfish` and gene-level versions).
- **Utilities**: `cpm`, `decideTests`, `estimateDisp`, `sampleWeights`.
- **Plots** that follow R's base graphics: `plotMDS`, `plotMD`, `plotQLDisp`, `plotBCV`, `plotSplice`.
- **MCP server** (`pip install 'edger-official[mcp]'`, command `edger-mcp`): lets an AI assistant run the recommended QL
  pipeline for you and export the equivalent edgeR R script. See the [MCP guide](https://github.com/lizhongc/edger-official/blob/main/docs/mcp.md).

## Coming from R

- Function names are the same as in R.
- Arguments use `_` instead of `.`: `keep.lib.sizes` → `keep_lib_sizes`. Defaults are R's.
- Integer `coef` is 0-based. Column names work as in R.
- The input is a DGEList or a PCList, never a count matrix.
- `or` is a Python keyword, so `binQLFTest` takes `or_`.

The [guide](https://github.com/lizhongc/edger-official/blob/main/docs/guide.md) shows the three pipelines in R and
Python side by side and lists every difference.

## Documentation

- [Tutorial](https://github.com/lizhongc/edger-official/blob/main/docs/tutorial/gse60450-edger.ipynb): from
  Salmon output to differential expression and differential transcript usage.
- [Guide](https://github.com/lizhongc/edger-official/blob/main/docs/guide.md): translating R calls, quantifier
  readers, plots, building from source, testing.
- [R vs edger](https://lizhongc.github.io/edger-official/comparison/GSE60450-R-vs-edger.html): a full
  analysis in both, compared value by value.
- [MCP guide](https://github.com/lizhongc/edger-official/blob/main/docs/mcp.md): using edger from an AI assistant.

## Citation

If you use edger, please cite edger
([CITATION.cff](https://github.com/lizhongc/edger-official/blob/main/CITATION.cff)) and the edgeR v4 paper:

Chen Y, Chen L, Lun ATL, Baldoni PL, Smyth GK (2025). edgeR v4: powerful differential analysis of sequencing
data with expanded functionality and improved support for small counts and larger datasets. *Nucleic Acids
Research* 53(2), gkaf018. https://doi.org/10.1093/nar/gkaf018

## Licence

GPL (>= 2), as edgeR, limma and R. The Netlib BLAS/LAPACK routines are under a modified BSD licence. See
[LICENSE](https://github.com/lizhongc/edger-official/blob/main/LICENSE),
[LICENSE-LAPACK](https://github.com/lizhongc/edger-official/blob/main/LICENSE-LAPACK) and
[NOTICE.md](https://github.com/lizhongc/edger-official/blob/main/NOTICE.md).

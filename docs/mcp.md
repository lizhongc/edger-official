# Using edger from an AI assistant (MCP server)

edger includes a server for the Model Context Protocol (MCP), the open standard that AI assistants such as Claude use to call tools on your computer.
With it, you can ask an assistant to run a differential expression analysis in plain language, and the assistant runs edgeR's recommended quasi-likelihood pipeline with edger.
Your data stay on your computer.

The server is deliberately narrow.
It offers the pipeline the edgeR authors recommend, in the recommended order, and makes the statistical choices that edgeR's documentation makes:

- genes are filtered with `filterByExpr` using the design, then TMM-normalized (`normLibSizes`);
- the model is fitted with `glmQLFit(robust=TRUE)` (edgeR 4 quasi-likelihood method);
- comparisons are tested with quasi-likelihood F-tests (`glmQLFTest`), optionally against a fold-change threshold;
- genes are called significant at a Benjamini-Hochberg false discovery rate of 0.05.

The assistant decides only what you must decide: the data, the design and the comparisons.
Designs that leave no residual degrees of freedom (no replicates) or that are not of full rank (confounded factors) are refused, and the assistant receives the reason, so it can tell you what to change (see [When a request is refused](#when-a-request-is-refused)); groups without replicates get a warning.
Every analysis can be exported as the equivalent edgeR R script, which gives results bitwise identical to edger's when run with the edgeR version that edger reproduces.

## Installation

```sh
pip install 'edger-official[mcp]'
```

This installs the `edger-mcp` command.
Register it with your assistant:

- **Claude Code**: `claude mcp add edger -- edger-mcp`
- **Claude Desktop**: add to `claude_desktop_config.json` (Settings → Developer → Edit Config):

  ```json
  {"mcpServers": {"edger": {"command": "edger-mcp"}}}
  ```

  If `edger-mcp` is not on the `PATH` that the app sees, give its full path (`which edger-mcp`).
- **Other MCP clients**: run `edger-mcp` as a stdio server.

## Tools

| Tool | What it does |
|---|---|
| `load_counts` | Read a count matrix (CSV or tab-delimited; first column feature IDs; optional annotation columns such as gene IDs) and a sample table. |
| `load_quantifications` | Read Salmon, kallisto, RSEM or oarfish output with `catch*`, at transcript or gene level, and a sample table. |
| `describe_data` | Samples per group, library sizes, sample table columns, model and tests so far. |
| `fit_model` | Design from an R-style formula (e.g. `~0+group`, `~0+group+batch`); checks; filtering, normalization and the QL fit; MDS and QL dispersion plots. |
| `test_contrast` | One comparison (e.g. `treated - control`), optionally with a fold-change threshold; numbers up/down at FDR 0.05, top genes, full table, MD plot. |
| `test_anova` | Several comparisons jointly, e.g. any difference among three groups. |
| `diff_splice` | Differential transcript or exon usage within genes (`diffSplice`, gene-level Simes test). |
| `export_r_script` | The edgeR R script that reproduces the analysis. |
| `list_analyses` | The analyses in this session. |

Result tables (CSV) and plots (PNG) are written to the output folder you name when loading the data.
Numbers in the tables are written in full precision.

## When a request is refused

A request that the server cannot carry out is answered with a tool error that gives the reason, which the assistant can pass on to you.
For example, a design in which batch is completely confounded with the groups is refused with

```
The design is not of full rank: column(s) ['batchB', 'batchC'] are combinations of other columns (for example, a batch
completely confounded with the groups). Remove or merge the confounded factor.
```

Other refusals name the missing file, column or sample, the contrast that cannot be parsed or is not a design column, or the step to run first (for example, `fit_model` before `test_contrast`).

## Example

> Load the counts in `~/project/counts.tsv` with the sample table `~/project/samples.csv`, grouped by `condition`, and write the results to `~/project/edgeR`.
> Compare `treated` with `control`, adjusting for `batch`, and give me the R script.

The assistant then calls `load_counts`, `describe_data`, `fit_model` with `~0+condition+batch`, `test_contrast` with `treated - control`, and `export_r_script`, and reports the numbers of up- and down-regulated genes and the file paths.

## Case study: GSE60450

This is a real session with edger 0.1.0, run as an assistant would run it.
The data are the 12 RNA-seq libraries of mouse mammary gland in GEO series GSE60450 (basal and luminal cells from virgin, pregnant and lactating mice, two per group), quantified with Salmon as described in the [tutorial](tutorial/gse60450-edger.ipynb).
The sample table `samples.csv` has one row per Salmon output folder:

```
sample,celltype,stage,group
SRR1552444,luminal,virgin,L.virgin
SRR1552445,luminal,virgin,L.virgin
SRR1552446,luminal,pregnant,L.pregnant
...
SRR1552455,basal,lactating,B.lactating
```

The request:

> My Salmon output for 12 mouse mammary gland samples is in `~/gse60450/Salmon` and the sample table is `~/gse60450/samples.csv`.
> Which transcripts change between pregnant and lactating luminal cells?
> Adjust for cell type too.
> Also check for differential transcript usage, and give me the R script so I can rerun it in R.
> Put the results in `~/gse60450/results`.

The assistant's tool calls and what the server returned:

| | Tool call | Server reply |
|---|---|---|
| 1 | `load_quantifications` (`salmon`, transcript level, groups from `group`) | 276,623 transcripts, 12 samples, 2 per group |
| 2 | `describe_data` | the sample table, groups and replicates |
| 3 | `fit_model` with `~0+group+celltype` | refused: *The design is not of full rank: column(s) ['luminal'] are combinations of other columns ... Remove or merge the confounded factor.* |
| 4 | `fit_model` with `~0+group` | 38,658 transcripts kept by `filterByExpr`, 6 residual degrees of freedom; MDS and QL dispersion plots |
| 5 | `test_contrast` with `L.lactating - L.pregnant` | 4,890 up and 4,410 down at FDR 0.05; top genes (casein transcripts of *Csn1s2b*, up 2<sup>8</sup> to 2<sup>10</sup>-fold); table and MD plot |
| 6 | the same, with `fold_change` 1.5 | 2,228 up and 1,663 down |
| 7 | `diff_splice` with gene column `GeneID` | refused: *No feature annotation column 'GeneID'. Available: [... 'EnsG', ..., 'GeneName', 'Type']* |
| 8 | `diff_splice` with gene column `EnsG` | 579 of 8,930 genes with differential transcript usage |
| 9 | `export_r_script` | `results/a1_edgeR.R` |

Two of the calls were refused, and each refusal told the assistant how to proceed.
Cell type is already part of each group (`L.*` and `B.*`), so it cannot be added to the design again; a comparison between two luminal groups is already within one cell type.
The Ensembl gene IDs that Salmon's Gencode transcript names carry are in the column `EnsG`.
In both cases the assistant corrected its call without needing to ask the user.

The output folder then holds the result tables (`a1_L.lactating_vs_L.pregnant.csv`, `a1_L.lactating_vs_L.pregnant_fc1.5.csv`, `a1_DTU_L.lactating_vs_L.pregnant.csv`), the plots (`a1_MDS.png`, `a1_QLDisp.png` and an MD plot per test), the design matrix and the R script.
Running the script in R with edgeR 5.0.0 printed the same numbers of up- and down-regulated transcripts, and all three of its tables were identical to edger's, value by value.

## The R script

`export_r_script` writes `<analysis>_edgeR.R`.
It reads the same input files (count matrices with `readr`, which parses numbers exactly as edger does; quantifier output with edgeR's `catch*` functions), reads the design matrix that edger used, and runs the same steps with the same contrasts.
Its tables are written next to edger's, with `_R` added to the file names, so the two can be compared value by value.

# Using edger from an AI assistant (MCP server)

edger includes a server for the Model Context Protocol (MCP), the open standard that AI assistants such as Claude use to call
tools on your computer. With it, you can ask an assistant to run a differential expression analysis in plain language, and the
assistant runs edgeR's recommended quasi-likelihood pipeline with edger. Your data stay on your computer.

The server is deliberately narrow. It offers the pipeline the edgeR authors recommend, in the recommended order, and makes the
statistical choices that edgeR's documentation makes:

- genes are filtered with `filterByExpr` using the design, then TMM-normalized (`normLibSizes`);
- the model is fitted with `glmQLFit(robust=TRUE)` (edgeR 4 quasi-likelihood method);
- comparisons are tested with quasi-likelihood F-tests (`glmQLFTest`), optionally against a fold-change threshold;
- genes are called significant at a Benjamini-Hochberg false discovery rate of 0.05.

The assistant decides only what you must decide: the data, the design and the comparisons. Designs that leave no residual degrees of freedom (no
replicates) or that are not of full rank (confounded factors) are refused with an explanation; groups without replicates
get a warning. Every analysis can be exported as the equivalent edgeR R script, which gives
results bitwise identical to edger's when run with the edgeR version that edger reproduces.

## Installation

```sh
pip install 'edger-official[mcp]'
```

This installs the `edger-mcp` command. Register it with your assistant:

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

Result tables (CSV) and plots (PNG) are written to the output folder you name when loading the data. Numbers in the tables are
written in full precision.

## Example

> Load the counts in `~/project/counts.tsv` with the sample table `~/project/samples.csv`, grouped by `condition`, and write the
> results to `~/project/edgeR`. Compare `treated` with `control`, adjusting for `batch`, and give me the R script.

The assistant then calls `load_counts`, `describe_data`, `fit_model` with `~0+condition+batch`, `test_contrast` with
`treated - control`, and `export_r_script`, and reports the numbers of up- and down-regulated genes and the file paths.

## The R script

`export_r_script` writes `<analysis>_edgeR.R`. It reads the same input files (count matrices with `readr`, which parses numbers
exactly as edger does; quantifier output with edgeR's `catch*` functions), reads the design matrix that edger used, and runs
the same steps with the same contrasts. Its tables are written next to edger's, with `_R` added to the file names, so the two can
be compared value by value.

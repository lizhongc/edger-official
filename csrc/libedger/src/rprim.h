/* rprim.h -- R primitives as plain C functions (src/rprim.c).
 *
 * The computation of edger's rcompat.c (R 4.6.1 semantics: long-double sums,
 * R's libm wrappers, nmath, LINPACK QR, BLAS %*%, LAPACK eigen, ...) without
 * Python. The loops are those of rcompat.c, so results are bitwise those of
 * edger.
 *
 * Rules:
 *   - call rshim_init() once before any function here: it sets R's NA, NaN and
 *     Inf constants;
 *   - matrices are column-major (Fortran order);
 *   - outputs go to caller-provided buffers of the stated length; they must
 *     not overlap the inputs unless stated;
 *   - int results: 0 on success, EDGER_ENOMEM if a work buffer could not be
 *     allocated, EDGER_EARG for invalid arguments; others are stated below.
 *   - as in edger, these functions do not run inside rshim_run. An R error()
 *     raised inside (LAPACK/BLAS argument errors through xerbla) aborts the
 *     process; the preconditions below rule those out. R warnings raised
 *     inside (edger_pow, edger_qf, edger_axis_ticks) are dropped.
 */
#ifndef EDGER_RPRIM_H
#define EDGER_RPRIM_H

#include <stddef.h>

#define EDGER_ENOMEM (-1)
#define EDGER_EARG (-2)

/* ---- elementwise: y[i] = f(x[i]) for i < n; y may equal x ---- */
void edger_log(const double *x, ptrdiff_t n, double *y);       /* R log(x) */
void edger_log2(const double *x, ptrdiff_t n, double *y);      /* R log2(x) */
void edger_log10(const double *x, ptrdiff_t n, double *y);     /* R log10(x) */
void edger_exp(const double *x, ptrdiff_t n, double *y);       /* R exp(x) */
void edger_log1p(const double *x, ptrdiff_t n, double *y);     /* R log1p(x) */
void edger_sqrt(const double *x, ptrdiff_t n, double *y);      /* R sqrt(x) */
void edger_lgamma(const double *x, ptrdiff_t n, double *y);    /* R lgamma(x) */
void edger_trigamma(const double *x, ptrdiff_t n, double *y);  /* R trigamma(x) */

/* R x ^ y, elementwise over n already-recycled values; z may equal x or y */
void edger_pow(const double *x, const double *y, ptrdiff_t n, double *z);

/* R pf(q, df1, df2, lower.tail, log.p) and qf(p, ...), elementwise over n values */
void edger_pf(const double *q, const double *df1, const double *df2, ptrdiff_t n,
              int lower_tail, int log_p, double *ans);
void edger_qf(const double *p, const double *df1, const double *df2, ptrdiff_t n,
              int lower_tail, int log_p, double *ans);

/* readr::read_tsv's double parser for one field of len bytes (not NUL-terminated).
 * Blanks trimmed; "" and "NA" give NA; inf, -inf, nan (any case) give Inf, -Inf, NaN;
 * a field that is not wholly a number gives NA. Bitwise as readr (not correctly rounded). */
double edger_parse_dbl(const char *s, ptrdiff_t len);

/* ---- reductions (long-double accumulation, as R) ---- */
double edger_sum(const double *x, ptrdiff_t n, int narm);      /* R sum(x, na.rm) */
double edger_mean(const double *x, ptrdiff_t n);               /* R mean(x) */
void edger_cumsum(const double *x, ptrdiff_t n, double *ans);  /* R cumsum(x); ans length n */

/* R colSums (op 0), colMeans (1), rowSums (2), rowMeans (3) of the n x p matrix x.
 * ans has length p (op 0, 1) or n (op 2, 3). narm (na.rm = TRUE) applies to ops 2 and 3. */
int edger_colsums(const double *x, ptrdiff_t n, ptrdiff_t p, int op, int narm, double *ans);

/* R rowsum(x, group, reorder = FALSE) of the n x p matrix x: group[j] in 0..ng-1 is the
 * 0-based group of row j; ans is ng x p */
void edger_rowsum(const double *x, ptrdiff_t n, ptrdiff_t p, const int *group, int ng, double *ans);

/* R optimize(f, c(lower, upper), tol)$minimum (Brent_fmin). As R, a non-finite f value
 * is replaced by -DBL_MAX (for -Inf) or DBL_MAX; *nwarn counts the replacements
 * (R's warning "NA/Inf replaced by maximum positive value"). nwarn may be NULL. */
double edger_optimize(double lower, double upper, double (*f)(double, void *), void *data,
                      double tol, int *nwarn);

/* ---- lowess ---- */

/* R lowess(x, y, f, iter, delta)$y for x already sorted ascending (stats' clowess);
 * ys has length n */
int edger_lowess(const double *x, const double *y, int n, double f, int iter, double delta, double *ys);

/* limma weighted_lowess(x, y, w, span, iter, delta): fitted values and robustness
 * weights, each of length n */
void edger_weighted_lowess(const double *x, const double *y, const double *w, int n, double span,
                           int iter, double delta, double *fitted, double *weights);

/* ---- LINPACK QR, BLAS, LAPACK ---- */

/* R qr(x, tol) (LINPACK dqrdc2). x (n x p) is overwritten by the compact QR; qraux and
 * pivot (1-based) have length p. */
int edger_qr(double *x, int n, int p, double tol, int *rank, double *qraux, int *pivot);

/* R qr.qty (transpose = 1) / qr.qy (transpose = 0) for the first k columns of a QR
 * from edger_qr (qr n x k used, qraux length k), y n x ny; ans n x ny.
 * qr is modified during the call and restored before it returns. */
void edger_qr_qy(double *qr, int n, int k, const double *qraux, const double *y, int ny,
                 int transpose, double *ans);

/* R backsolve(r, b, k, upper.tri, transpose): r is nrr x (>= k), b is nrb x ncb with
 * nrb >= k; ans is k x ncb. Returns i > 0 if r[i, i] (1-based) is the first zero on the
 * diagonal (R's "singular matrix in 'backsolve'"); ans is then not written.
 * Precondition: 0 <= k <= nrr and k <= ncol(r). */
int edger_backsolve(const double *r, int nrr, const double *b, int nrb, int ncb, int k,
                    int upper, int trans, double *ans);

/* R x %*% y (options(matprod = "default")): x nrx x ncx, y nry x ncy, z nrx x ncy.
 * Returns EDGER_EARG if ncx != nry (R's "non-conformable arguments"). */
int edger_matprod(const double *x, int nrx, int ncx, const double *y, int nry, int ncy, double *z);

/* stats C_Cdqrls(x, y, tol, FALSE), as used by lm.wfit, for one response vector y
 * (length n). qr (n x p) holds x on entry and the compact QR on return. coef, pivot
 * (1-based) and qraux have length p; resid and effects length n. *pivoted is 1 if the
 * columns were pivoted. */
int edger_cdqrls(double *qr, int n, int p, const double *y, double tol, double *coef, double *resid,
                 double *effects, int *rank, int *pivot, double *qraux, int *pivoted);

/* The symmetric branch of R eigen() (La_rs, only.values = FALSE): LAPACK dsyevr on the
 * lower triangle of the n x n matrix x, which is destroyed. values (length n) come back
 * ascending, vectors (n x n) in the same order; eigen() reverses both.
 * Returns i > 0 for LAPACK info = i (R's "error code %d from Lapack routine 'dsyevr'").
 * Precondition: n >= 1. */
int edger_la_rs(double *x, int n, double *values, double *vectors);

/* R sort.int(x, partial = k) for n doubles without NA, in place (rPsort2).
 * Returns EDGER_EARG unless 1 <= k <= n. */
int edger_psort(double *x, int n, int k);

/* The default axis of a base-graphics plot for the data range (min, max) and axis style
 * 'r' or 'i': usr = par("usr") (2 values), axp = par("xaxp") (3 values), at = axTicks()
 * (GScale, GAxisPars with GEPretty, CreateAtVector).
 * Returns the number of ticks m; at is written only if at_len >= m (call again with a
 * larger buffer otherwise). Returns EDGER_EARG for another style. */
int edger_axis_ticks(double min, double max, int style, double *usr, double *axp, double *at, int at_len);

#endif

/* rprim.c -- R primitives as plain C functions (declared in rprim.h).
 *
 * The computation of edger's rcompat.c, without Python: each function takes
 * pointers and sizes instead of NumPy arrays and writes into caller-provided
 * buffers. The loops are copied from rcompat.c unchanged (same statement
 * order, LDOUBLE accumulators), so results are bitwise those of edger.
 * Static helpers come verbatim from R (the three .inc excerpts); the loops
 * around them are transcribed from the R 4.6.1 sources named in each comment.
 */
#include <stdlib.h>
#include <string.h>

#define R_NO_REMAP
#define EDGER_R_INTERNALS   /* LDOUBLE, R_POW, ... from R's Defn.h/arithmetic.h (rapi.h) */
#include "edger.h"
#include "rprim.h"

/* verbatim R excerpts: R_log, logbase, Rsqrt, Rexp, f_x_x, Rexpm1, Rlog1p;
 * mayHaveNaNOrInf, internal_matprod (defines MATPROD_BODY), simple_matprod */
#include "arith_math1.inc"
#include "array_matprod.inc"
/* stats' static fsquare/fcube would clash with edgeR's global ones (helper.h) */
#define fsquare stats_fsquare
#define fcube stats_fcube
#include "stats_lowess.inc"
#undef fsquare
#undef fcube

/* ------------------------------------------------------------------ */
/* elementwise functions                                               */

/* math1() of src/main/arithmetic.c: y = f(x), incoming NaN preserved */
static void apply_math1(const double *x, ptrdiff_t n, double *y, double (*f)(double))
{
    for (ptrdiff_t i = 0; i < n; i++)
    {
        double xi = x[i];
        y[i] = f(xi);
        if (ISNAN(y[i]) && ISNAN(xi))
        {
            y[i] = xi;
        }
    }
}

/* math1_ari() of src/main/arithmetic.c: x == arg gives res exactly */
static void apply_math1_ari(const double *x, ptrdiff_t n, double *y, double (*f)(double), double arg, double res)
{
    for (ptrdiff_t i = 0; i < n; i++)
    {
        double xi = x[i];
        if (xi == arg)
        {
            y[i] = res;
        }
        else
        {
            y[i] = f(xi);
        }
        if (ISNAN(y[i]) && ISNAN(xi))
        {
            y[i] = xi;
        }
    }
}

static double log2_base(double x)
{
    return logbase(x, 2.0);
}

static double log10_base(double x)
{
    return logbase(x, 10.0);
}

void edger_log(const double *x, ptrdiff_t n, double *y) { apply_math1(x, n, y, R_log); }
void edger_sqrt(const double *x, ptrdiff_t n, double *y) { apply_math1(x, n, y, Rsqrt); }
void edger_exp(const double *x, ptrdiff_t n, double *y) { apply_math1_ari(x, n, y, Rexp, 0., 1.); }
void edger_log1p(const double *x, ptrdiff_t n, double *y) { apply_math1_ari(x, n, y, Rlog1p, 0., 0.); }
void edger_lgamma(const double *x, ptrdiff_t n, double *y) { apply_math1(x, n, y, Rf_lgammafn); }
void edger_trigamma(const double *x, ptrdiff_t n, double *y) { apply_math1(x, n, y, Rf_trigamma); }

/* R: log2(x) / log10(x) = math2(x, base, logbase) with if_NA_Math2_set (base is never NA) */
static void log_base_apply(const double *x, ptrdiff_t n, double *y, double (*f)(double))
{
    for (ptrdiff_t i = 0; i < n; i++)
    {
        if (ISNA(x[i]))
        {
            y[i] = NA_REAL;
        }
        else if (ISNAN(x[i]))
        {
            y[i] = R_NaN;
        }
        else
        {
            y[i] = f(x[i]);
        }
    }
}

void edger_log2(const double *x, ptrdiff_t n, double *y) { log_base_apply(x, n, y, log2_base); }
void edger_log10(const double *x, ptrdiff_t n, double *y) { log_base_apply(x, n, y, log10_base); }

/* R: x ^ y (real_binary POWOP: R_POW elementwise); x and y already recycled */
void edger_pow(const double *x, const double *e, ptrdiff_t n, double *z)
{
    for (ptrdiff_t i = 0; i < n; i++)
    {
        z[i] = e[i] == 2.0 ? x[i] * x[i] : R_pow(x[i], e[i]);
    }
}

/* R: pf(q, df1, df2, lower.tail, log.p) = math3_2 of stats distn.c */
void edger_pf(const double *a, const double *b, const double *c, ptrdiff_t n, int lower, int logp, double *y)
{
    for (ptrdiff_t i = 0; i < n; i++)
    {
        if (ISNA(a[i]) || ISNA(b[i]) || ISNA(c[i]))
        {
            y[i] = NA_REAL;
        }
        else if (ISNAN(a[i]) || ISNAN(b[i]) || ISNAN(c[i]))
        {
            y[i] = R_NaN;
        }
        else
        {
            y[i] = Rf_pf(a[i], b[i], c[i], lower, logp);
        }
    }
}

/* R: qf(p, df1, df2, lower.tail, log.p) = math3_2 of stats distn.c */
void edger_qf(const double *a, const double *b, const double *c, ptrdiff_t n, int lower, int logp, double *y)
{
    for (ptrdiff_t i = 0; i < n; i++)
    {
        if (ISNA(a[i]) || ISNA(b[i]) || ISNA(c[i]))
        {
            y[i] = NA_REAL;
        }
        else if (ISNAN(a[i]) || ISNAN(b[i]) || ISNAN(c[i]))
        {
            y[i] = R_NaN;
        }
        else
        {
            y[i] = Rf_qf(a[i], b[i], c[i], lower, logp);
        }
    }
}

/* readr::read_tsv's double parser (vroom 1.7.1, the BSD/Tcl strtod algorithm). It is not correctly rounded:
 * at most 18 mantissa digits are used (the rest are dropped), the mantissa is 1e9 * (first digits) + (last 9
 * digits), the decimal exponent is clamped to 307, and the power of ten is built by repeated squaring and then
 * multiplied or divided in. This reproduces readr bitwise (checked against R's catch* readers).
 * Leading and trailing blanks are trimmed; "" and "NA" give NA; inf, -inf and nan (any case) give Inf, -Inf, NaN;
 * a field that is not wholly a number gives NA, as readr does (with a warning there). */
double edger_parse_dbl(const char *s, ptrdiff_t n)
{
    static const double p10[] = {1e1, 1e2, 1e4, 1e8, 1e16, 1e32, 1e64, 1e128, 1e256};
    const int maxexp = 307;
    while (n > 0 && (*s == ' ' || *s == '\t'))
    {
        s++;
        n--;
    }
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r'))
    {
        n--;
    }
    if (n == 0 || (n == 2 && s[0] == 'N' && s[1] == 'A'))
    {
        return NA_REAL;
    }
    ptrdiff_t i = 0;
    int neg = 0;
    if (s[i] == '+' || s[i] == '-')
    {
        neg = s[i] == '-';
        i++;
    }
    if (n - i == 3)
    {
        char a = (char)(s[i] | 0x20), b = (char)(s[i + 1] | 0x20), c = (char)(s[i + 2] | 0x20);
        if (a == 'i' && b == 'n' && c == 'f')
        {
            return neg ? R_NegInf : R_PosInf;
        }
        if (a == 'n' && b == 'a' && c == 'n')
        {
            return R_NaN;
        }
    }
    int digits[18], nd = 0, mant = 0, decpt = -1;
    for (; i < n && ((s[i] >= '0' && s[i] <= '9') || (s[i] == '.' && decpt < 0)); i++, mant++)
    {
        if (s[i] == '.')
        {
            decpt = mant;
        }
        else if (nd < 18)
        {
            digits[nd++] = s[i] - '0';
        }
    }
    if (decpt < 0)
    {
        decpt = mant;
    }
    else
    {
        mant--;
    }
    int fracexp;
    if (mant > 18)
    {
        fracexp = decpt - 18;
        mant = 18;
    }
    else
    {
        fracexp = decpt - mant;
    }
    if (mant == 0)
    {
        return (i == n) ? (neg ? -0.0 : 0.0) : NA_REAL;
    }
    int k = 0, frac1 = 0, frac2 = 0;
    for (; mant - k > 9; k++)
    {
        frac1 = 10 * frac1 + digits[k];
    }
    for (; k < mant; k++)
    {
        frac2 = 10 * frac2 + digits[k];
    }
    double fraction = (1.0e9 * frac1) + frac2;
    int exp = 0, esign = 0;
    if (i < n && (s[i] == 'e' || s[i] == 'E'))
    {
        i++;
        if (i < n && (s[i] == '+' || s[i] == '-'))
        {
            esign = s[i] == '-';
            i++;
        }
        if (i == n || s[i] < '0' || s[i] > '9')
        {
            return NA_REAL;
        }
        for (; i < n && s[i] >= '0' && s[i] <= '9'; i++)
        {
            if (exp < 100000)
            {
                exp = exp * 10 + (s[i] - '0');
            }
        }
    }
    if (i != n)
    {
        return NA_REAL;
    }
    exp = esign ? fracexp - exp : fracexp + exp;
    int eneg = exp < 0;
    if (eneg)
    {
        exp = -exp;
    }
    if (exp > maxexp)
    {
        exp = maxexp;
    }
    double dblexp = 1.0;
    for (int d = 0; exp != 0; exp >>= 1, d++)
    {
        if (exp & 1)
        {
            dblexp *= p10[d];
        }
    }
    fraction = eneg ? fraction / dblexp : fraction * dblexp;
    return neg ? -fraction : fraction;
}

/* ------------------------------------------------------------------ */
/* reductions (long double accumulation as in R)                        */

/* R: sum(x, na.rm) for doubles = rsum() of src/main/summary.c */
double edger_sum(const double *x, ptrdiff_t n, int narm)
{
    LDOUBLE s = 0.0;
    for (ptrdiff_t k = 0; k < n; k++)
    {
        if (!narm || !ISNAN(x[k]))
        {
            s += x[k];
        }
    }
    double value;
    if (s > DBL_MAX)
    {
        value = R_PosInf;
    }
    else if (s < -DBL_MAX)
    {
        value = R_NegInf;
    }
    else
    {
        value = (double) s;
    }
    return value;
}

/* R: mean(x) for doubles = real_mean() of src/main/summary.c */
double edger_mean(const double *dx, ptrdiff_t n)
{
    LDOUBLE s = 0.0;
    for (ptrdiff_t k = 0; k < n; k++)
    {
        s += dx[k];
    }
    int finite_s = R_FINITE((double) s) != 0;
    if (finite_s)
    {
        s /= n;
    }
    else
    {
        s = 0.;
        for (ptrdiff_t k = 0; k < n; k++)
        {
            s += dx[k] / n;
        }
    }
    if (finite_s && R_FINITE((double) s))
    {
        LDOUBLE t = 0.0;
        for (ptrdiff_t k = 0; k < n; k++)
        {
            t += (dx[k] - s);
        }
        s += t / n;
    }
    else if (R_FINITE((double) s))
    {
        LDOUBLE t = 0.0;
        for (ptrdiff_t k = 0; k < n; k++)
        {
            t += (dx[k] - s) / n;
        }
        s += t;
    }
    return (double) s;
}

/* R: cumsum(x) for doubles = cumsum() of src/main/cum.c */
void edger_cumsum(const double *rx, ptrdiff_t n, double *rs)
{
    LDOUBLE sum = 0.;
    for (ptrdiff_t i = 0; i < n; i++)
    {
        sum += rx[i];
        rs[i] = (double) sum;
    }
}

/* R: colSums / colMeans (op 0/1) and rowSums / rowMeans (op 2/3) for a
 * double matrix = do_colsum() of src/main/array.c; na.rm = TRUE is supported
 * for the row ops */
int edger_colsums(const double *x, ptrdiff_t n, ptrdiff_t p, int op, int narm, double *ans)
{
    if (op < 0 || op > 3)
    {
        return EDGER_EARG;
    }
    if (op <= 1)
    {
        for (ptrdiff_t j = 0; j < p; j++)
        {
            const double *rx = x + n * j;
            LDOUBLE sum = 0.;
            for (ptrdiff_t i = 0; i < n; i++)
            {
                sum += *rx++;
            }
            if (op == 1)
            {
                sum /= n;
            }
            ans[j] = (double) sum;
        }
    }
    else
    {
        LDOUBLE *rans = calloc(n > 0 ? n : 1, sizeof(LDOUBLE));
        int *Cnt = (narm && op == 3) ? calloc(n > 0 ? n : 1, sizeof(int)) : NULL;
        if (rans == NULL || (narm && op == 3 && Cnt == NULL))
        {
            free(rans);
            free(Cnt);
            return EDGER_ENOMEM;
        }
        for (ptrdiff_t j = 0; j < p; j++)
        {
            LDOUBLE *ra = rans;
            const double *rx = x + n * j;
            if (!narm)
            {
                for (ptrdiff_t i = 0; i < n; i++)
                {
                    *ra++ += *rx++;
                }
            }
            else
            {
                for (ptrdiff_t i = 0; i < n; i++, ra++, rx++)
                {
                    if (!ISNAN(*rx))
                    {
                        *ra += *rx;
                        if (op == 3)
                        {
                            Cnt[i]++;
                        }
                    }
                }
            }
        }
        if (op == 3)
        {
            if (!narm)
            {
                for (ptrdiff_t i = 0; i < n; i++)
                {
                    rans[i] /= p;
                }
            }
            else
            {
                for (ptrdiff_t i = 0; i < n; i++)
                {
                    rans[i] /= Cnt[i];
                }
            }
        }
        free(Cnt);
        for (ptrdiff_t i = 0; i < n; i++)
        {
            ans[i] = (double) rans[i];
        }
        free(rans);
    }
    return 0;
}

/* R: rowsum(x, group, reorder=FALSE) for a double matrix = rowsum() of
 * src/main/unique.c; gi holds 0-based group indices (first-appearance order) */
void edger_rowsum(const double *x, ptrdiff_t n, ptrdiff_t p, const int *gi, int ng, double *pa)
{
    memset(pa, 0, (size_t)ng * (size_t)p * sizeof(double));
    for (ptrdiff_t i = 0; i < p; i++)
    {
        for (ptrdiff_t j = 0; j < n; j++)
        {
            pa[gi[j] + ng * i] += x[j + n * i];
        }
    }
}

/* ------------------------------------------------------------------ */
/* optimize(): edgeR's brent_fmin (= R's Brent_fmin) with R's fcn1()    */

typedef struct
{
    double (*f)(double, void *);
    void *data;
    int nwarn;    /* non-finite values replaced, as R warns */
} brent_info;

/* fcn1() of src/library/stats/src/optimize.c for a double result */
static double brent_call(double x, void *v)
{
    brent_info *info = v;
    double y = info->f(x, info->data);
    if (!R_FINITE(y))
    {
        info->nwarn++;
        if (y == R_NegInf)
        {
            return -DBL_MAX;
        }
        return DBL_MAX;
    }
    return y;
}

/* R: optimize(f, c(lower, upper), tol)$minimum */
double edger_optimize(double lower, double upper, double (*f)(double, void *), void *data, double tol, int *nwarn)
{
    brent_info info = {f, data, 0};
    double x = brent_fmin(lower, upper, brent_call, &info, tol);
    if (nwarn)
    {
        *nwarn = info.nwarn;
    }
    return x;
}

/* ------------------------------------------------------------------ */
/* lowess: stats::lowess (R's clowess, stats_lowess.inc); weightedLowess via limma */

/* R: lowess(x, y, f, iter, delta)$y with x already sorted (as stats::lowess
 * sorts before calling clowess); clowess does not write x or y */
int edger_lowess(const double *x, const double *y, int n, double f, int iter, double delta, double *ys)
{
    double *rw = calloc(n > 0 ? n : 1, sizeof(double));
    double *res = calloc(n > 0 ? n : 1, sizeof(double));
    int status = EDGER_ENOMEM;
    if (rw && res)
    {
        memset(ys, 0, (size_t)(n > 0 ? n : 0) * sizeof(double));
        clowess((double *)x, (double *)y, n, f, iter, delta, ys, rw, res);
        status = 0;
    }
    free(rw);
    free(res);
    return status;
}

/* limma .Call("weighted_lowess", x, y, w, span, iter, delta): (fitted, weights) */
void edger_weighted_lowess(const double *x, const double *y, const double *w, int n, double span,
                           int iter, double delta, double *fitted, double *weights)
{
    memset(fitted, 0, (size_t)(n > 0 ? n : 0) * sizeof(double));
    memset(weights, 0, (size_t)(n > 0 ? n : 0) * sizeof(double));
    lowess(x, y, w, n, span, iter, delta, fitted, weights);
}

/* ------------------------------------------------------------------ */
/* LINPACK QR and BLAS                                                  */

/* R: qr(x, tol)  (qr.default, LAPACK = FALSE) */
int edger_qr(double *x, int n, int p, double tol, int *rank, double *qraux, int *piv)
{
    double *work = calloc(2 * (size_t)(p > 0 ? p : 1), sizeof(double));
    if (work == NULL)
    {
        return EDGER_ENOMEM;
    }
    memset(qraux, 0, (size_t)(p > 0 ? p : 0) * sizeof(double));
    for (int i = 0; i < p; i++)
    {
        piv[i] = i + 1;
    }
    *rank = 0;
    F77_CALL(dqrdc2)(x, &n, &n, &p, &tol, rank, qraux, piv, work);
    free(work);
    return 0;
}

/* R: qr.qty / qr.qy (transpose = 1 / 0); dqrsl restores qr's diagonal on return */
void edger_qr_qy(double *qr, int n, int k, const double *qraux, const double *y, int ny, int transpose, double *out)
{
    memcpy(out, y, (size_t)n * (size_t)ny * sizeof(double));
    if (transpose)
    {
        F77_CALL(dqrqty)(qr, &n, &k, (double *)qraux, (double *)y, &ny, out);
    }
    else
    {
        F77_CALL(dqrqy)(qr, &n, &k, (double *)qraux, (double *)y, &ny, out);
    }
}

/* R: backsolve(r, b, k, upper.tri, transpose) = do_backsolve of src/main/array.c */
int edger_backsolve(const double *rr, int nrr, const double *bb, int nrb, int ncb, int k, int upper, int trans, double *z)
{
    for (int i = 0; i < k; i++)
    {
        if (rr[i * (size_t)(nrr + 1)] == 0.0)
        {
            return i + 1;
        }
    }
    for (int j = 0; j < ncb; j++)
    {
        memcpy(z + (size_t)j * k, bb + (size_t)j * nrb, (size_t)k * sizeof(double));
    }
    double one = 1.0;
    if (k > 0 && ncb > 0)
    {
        F77_CALL(dtrsm)("L", upper ? "U" : "L", trans ? "T" : "N", "N", &k, &ncb, &one,
                        (double *)rr, &nrr, z, &k FCONE FCONE FCONE FCONE);
    }
    return 0;
}

/* R: x %*% y = matprod() of src/main/array.c with options(matprod="default") */
int edger_matprod(const double *cx, int nrx, int ncx, const double *cy, int nry, int ncy, double *z)
{
    if (ncx != nry)
    {
        return EDGER_EARG;
    }
    double *x = (double *)cx, *y = (double *)cy;
    R_xlen_t NRX = nrx, NRY = nry;
    memset(z, 0, (size_t)nrx * (size_t)ncy * sizeof(double));
    if (nrx == 0 || ncx == 0 || nry == 0 || ncy == 0)
    {
        /* zeros already */
    }
    else if (mayHaveNaNOrInf(x, NRX * ncx) || mayHaveNaNOrInf(y, NRY * ncy))
    {
        simple_matprod(x, nrx, ncx, y, nry, ncy, z);
    }
    else
    {
        double one = 1.0, zero = 0.0;
        int ione = 1;
        if (ncy == 1)
        {
            F77_CALL(dgemv)("N", &nrx, &ncx, &one, x, &nrx, y, &ione, &zero, z, &ione FCONE);
        }
        else if (nrx == 1)
        {
            F77_CALL(dgemv)("T", &nry, &ncy, &one, y, &nry, x, &ione, &zero, z, &ione FCONE);
        }
        else
        {
            F77_CALL(dgemm)("N", "N", &nrx, &ncy, &ncx, &one, x, &nrx, y, &nry, &zero, z, &nrx FCONE FCONE);
        }
    }
    return 0;
}

/* stats C_Cdqrls(x, y, tol, FALSE) used by lm.wfit: y is a vector */
int edger_cdqrls(double *qr, int n, int p, const double *y, double tol, double *coef, double *resid,
                 double *eff, int *rank, int *ip, double *qraux, int *pivoted)
{
    int ny = 1;
    double *work = calloc(2 * (size_t)(p > 0 ? p : 1), sizeof(double));
    if (work == NULL)
    {
        return EDGER_ENOMEM;
    }
    memset(coef, 0, (size_t)(p > 0 ? p : 0) * sizeof(double));
    memset(qraux, 0, (size_t)(p > 0 ? p : 0) * sizeof(double));
    memcpy(resid, y, (size_t)(n > 0 ? n : 0) * sizeof(double));
    memcpy(eff, y, (size_t)(n > 0 ? n : 0) * sizeof(double));
    *rank = 0;
    for (int i = 0; i < p; i++)
    {
        ip[i] = i + 1;
    }
    F77_CALL(dqrls)(qr, &n, &p, (double *)y, &ny, &tol, coef, resid, eff, rank, ip, qraux, work);
    *pivoted = 0;
    for (int i = 0; i < p; i++)
    {
        if (ip[i] != i + 1)
        {
            *pivoted = 1;
            break;
        }
    }
    free(work);
    return 0;
}

/* ------------------------------------------------------------------ */
/* eigen, partial sort, axis ticks                                      */

/* R: La_rs(x, only.values = FALSE) of src/modules/lapack/Lapack.c, the
 * symmetric branch of eigen(): LAPACK dsyevr ("V", "A", "L", abstol 0) on
 * x after a workspace query. Values come back ascending; eigen() reverses
 * values and vectors in R code. */
int edger_la_rs(double *rx, int n, double *rvalues, double *rz)
{
    char jobv[2] = "V", uplo[2] = "L", range[2] = "A";
    double vl = 0.0, vu = 0.0, abstol = 0.0, tmp;
    int il = 0, iu = 0, m, info = 0, lwork = -1, liwork = -1, itmp;
    int *isuppz = malloc(2 * (size_t)(n > 0 ? n : 1) * sizeof(int));
    double *work = NULL;
    int *iwork = NULL;
    int status = EDGER_ENOMEM;
    if (isuppz)
    {
        memset(rvalues, 0, (size_t)(n > 0 ? n : 0) * sizeof(double));
        memset(rz, 0, (size_t)n * (size_t)n * sizeof(double));
        F77_CALL(dsyevr)(jobv, range, uplo, &n, rx, &n, &vl, &vu, &il, &iu, &abstol, &m, rvalues,
                         rz, &n, isuppz, &tmp, &lwork, &itmp, &liwork, &info FCONE FCONE FCONE);
        if (info == 0)
        {
            lwork = (int)tmp;
            liwork = itmp;
            work = malloc((size_t)lwork * sizeof(double));
            iwork = malloc((size_t)liwork * sizeof(int));
            if (work && iwork)
            {
                F77_CALL(dsyevr)(jobv, range, uplo, &n, rx, &n, &vl, &vu, &il, &iu, &abstol, &m, rvalues,
                                 rz, &n, isuppz, work, &lwork, iwork, &liwork, &info FCONE FCONE FCONE);
                status = info;
            }
        }
        else
        {
            status = info;
        }
    }
    free(isuppz);
    free(work);
    free(iwork);
    return status;
}

/* R: sort.int(x, partial = k) for a double vector without NAs and one 1-based
 * index k: do_psort -> Psort0 -> rPsort2(x, 0, n-1, k-1) (src/main/sort.c);
 * nothing to do when n < 2 */
int edger_psort(double *x, int n, int k)
{
    if (k < 1 || k > n)
    {
        return EDGER_EARG;
    }
    if (n >= 2)
    {
        rPsort(x, n, k - 1);
    }
    return 0;
}

/* R_ext/GraphicsEngine.h; defined in the verbatim excerpt src/engine_subset.c */
void GEPretty(double *lo, double *up, int *ndiv);

/* Default axis of a base-graphics plot for data range (min, max) and axis
 * style 'r' (extend by 4%) or 'i', as par("usr"), par("xaxp") and axTicks():
 * GScale (src/library/graphics/src/graphics.c, linear branch), GAxisPars
 * (src/main/graphics.c, linear branch, which calls GEPretty -> R_pretty)
 * with n = par("lab")[1] = 5, and CreateAtVector (src/main/plot.c, linear
 * branch). R_pretty and GEPretty are R's own code (verbatim excerpts). */
int edger_axis_ticks(double min, double max, int style, double *usr, double *axp_out, double *at, int at_len)
{
    int n = 5;
    if (style != 'r' && style != 'i')
    {
        return EDGER_EARG;
    }
    /* GScale */
#define EPS_FAC_1 16
    if (!R_FINITE(min))
    {
        min = .45 * ((min < 0) ? -DBL_MAX : DBL_MAX);
    }
    if (!R_FINITE(max))
    {
        max = .45 * ((max < 0) ? -DBL_MAX : DBL_MAX);
    }
    double temp = fmax2(fabs(max), fabs(min));
    if (temp == 0)
    {
        min = -1;
        max = 1;
    }
    else
    {
        double tf = (temp > 1) ? (temp * DBL_EPSILON) * EPS_FAC_1 : (temp * EPS_FAC_1) * DBL_EPSILON;
        if (tf == 0)
        {
            tf = DBL_MIN;
        }
        if (fabs(max - min) < tf)
        {
            temp *= (min == max) ? .4 : 1e-2;
            min -= temp;
            max += temp;
        }
    }
    if (style == 'r')
    {
        temp = (temp > 100 ? 0.04 * max - 0.04 * min : 0.04 * (max - min));
        double d;
        d = min - temp;
        if (R_FINITE(d))
        {
            min = d;
        }
        else
        {
            min = (d < 0) ? -DBL_MAX : DBL_MAX;
        }
        d = max + temp;
        if (R_FINITE(d))
        {
            max = d;
        }
        else
        {
            max = (d < 0) ? -DBL_MAX : DBL_MAX;
        }
    }
    double usr0 = min, usr1 = max;

    /* GAxisPars, linear */
#define EPS_FAC_2 16
    bool swap = min > max;
    if (swap)
    {
        double t = min;
        min = max;
        max = t;
    }
    double min_o = min, max_o = max;
    GEPretty(&min, &max, &n);
    double t_ = fmax2(fabs(max), fabs(min)),
           tf = (t_ > 1) ? (t_ * DBL_EPSILON) * EPS_FAC_2 : (t_ * EPS_FAC_2) * DBL_EPSILON;
    if (tf == 0)
    {
        tf = DBL_MIN;
    }
    if (fabs(max - min) <= tf)
    {
        min = min_o;
        max = max_o;
        double eps = .005 * (max - min);
        min += eps;
        max -= eps;
        n = 1;
    }
    if (swap)
    {
        double t = min;
        min = max;
        max = t;
    }

    /* CreateAtVector, linear */
#define SMALL_F 100.
    double axp[3] = {min, max, n};
    int nint = (int)(fabs(axp[2]) + 0.25);
    double dn = imax2(1, nint), rng = axp[1] - axp[0], small, a_i;
    usr[0] = usr0;
    usr[1] = usr1;
    axp_out[0] = axp[0];
    axp_out[1] = axp[1];
    axp_out[2] = n;
    if (at_len < nint + 1)
    {
        return nint + 1;
    }
    double *rat = at;
    if (!R_FINITE(rng))
    {
        double at_ = axp[0] / dn;
        rng = axp[1] / dn - at_;
        small = fabs(rng) / SMALL_F;
        int n2 = nint / 2, i;
        for (i = 0; i <= n2; i++)
        {
            a_i = axp[0] + i * rng;
            rat[i] = (fabs(a_i) < small) ? 0. : a_i;
        }
        for (int i2 = 0; i2 < nint - n2; i2++)
        {
            i = nint - i2;
            a_i = axp[1] - i2 * rng;
            rat[i] = (fabs(a_i) < small) ? 0. : a_i;
        }
    }
    else
    {
        small = fabs(rng) / SMALL_F / dn;
        for (int i = 0; i <= nint; i++)
        {
            a_i = axp[0] + (i / dn) * rng;
            rat[i] = (fabs(a_i) < small) ? 0. : a_i;
        }
    }
    return nint + 1;
}

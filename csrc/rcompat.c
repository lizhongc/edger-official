/* rcompat.c -- R semantics for the Python glue code.
 *
 * The edgeR/limma R code that edger ports to Python does its arithmetic
 * through R primitives whose results are not those of NumPy:
 *   - log, exp, log1p, sqrt, log2, ^ use R wrappers around libm (R_log,
 *     Rexp, Rlog1p, Rsqrt, logbase, R_POW); NumPy may use its own SIMD code;
 *   - sum, mean, cumsum, colSums, rowSums, rowMeans accumulate in long double;
 *   - lgamma, trigamma, pf come from R's nmath;
 *   - %*% calls BLAS dgemv/dgemm (or a plain loop when NaN/Inf may be present);
 *   - optimize, lowess, qr, qr.qty, qr.qy, backsolve and lm.wfit call
 *     Brent_fmin, clowess, LINPACK and BLAS routines.
 * The computation is libedger's (csrc/libedger/src/rprim.c, the edger_*
 * functions of libedger.h). This file only converts between Python objects
 * and C buffers: each r_* function parses its arguments, makes the NumPy
 * arrays, calls one edger_* function and turns its return code into a Python
 * exception. All are checked bitwise against R in tests/test_tier1.py.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL edger_ARRAY_API
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <float.h>

#include "libedger.h"

/* ------------------------------------------------------------------ */
/* helpers                                                              */

/* new float64 array (Fortran order) with the shape of a */
static PyArrayObject *new_like(PyArrayObject *a)
{
    return (PyArrayObject *)PyArray_NewLikeArray(a, NPY_FORTRANORDER, PyArray_DescrFromType(NPY_DOUBLE), 0);
}

/* any array-like -> float64 Fortran-contiguous array (new reference) */
static PyArrayObject *as_double(PyObject *o)
{
    return (PyArrayObject *)PyArray_FROMANY(o, NPY_DOUBLE, 0, 0, NPY_ARRAY_F_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST);
}

#define DPTR(o) ((double *)PyArray_DATA((PyArrayObject *)(o)))
#define IPTR(o) ((int *)PyArray_DATA((PyArrayObject *)(o)))

/* ------------------------------------------------------------------ */
/* elementwise functions                                               */

/* y = f(x) elementwise, y a new array shaped like x */
static PyObject *apply(PyObject *args, void (*f)(const double *, ptrdiff_t, double *))
{
    PyObject *o;
    if (!PyArg_ParseTuple(args, "O", &o))
    {
        return NULL;
    }
    PyArrayObject *a = as_double(o);
    if (a == NULL)
    {
        return NULL;
    }
    PyArrayObject *r = new_like(a);
    if (r)
    {
        f(PyArray_DATA(a), PyArray_SIZE(a), PyArray_DATA(r));
    }
    Py_DECREF(a);
    return (PyObject *)r;
}

/* R: log(x), sqrt(x), exp(x), log1p(x), lgamma(x), trigamma(x), log2(x), log10(x) */
static PyObject *r_log(PyObject *self, PyObject *args) { return apply(args, edger_log); }
static PyObject *r_sqrt(PyObject *self, PyObject *args) { return apply(args, edger_sqrt); }
static PyObject *r_exp(PyObject *self, PyObject *args) { return apply(args, edger_exp); }
static PyObject *r_log1p(PyObject *self, PyObject *args) { return apply(args, edger_log1p); }
static PyObject *r_lgamma(PyObject *self, PyObject *args) { return apply(args, edger_lgamma); }
static PyObject *r_trigamma(PyObject *self, PyObject *args) { return apply(args, edger_trigamma); }
static PyObject *r_log2(PyObject *self, PyObject *args) { return apply(args, edger_log2); }
static PyObject *r_log10(PyObject *self, PyObject *args) { return apply(args, edger_log10); }

/* R: x ^ y elementwise; x and y already broadcast */
static PyObject *r_pow(PyObject *self, PyObject *args)
{
    PyObject *ox, *oy;
    if (!PyArg_ParseTuple(args, "OO", &ox, &oy))
    {
        return NULL;
    }
    PyArrayObject *a = as_double(ox), *b = as_double(oy), *r = NULL;
    if (a && b && PyArray_SIZE(a) == PyArray_SIZE(b))
    {
        r = new_like(a);
        if (r)
        {
            edger_pow(PyArray_DATA(a), PyArray_DATA(b), PyArray_SIZE(a), PyArray_DATA(r));
        }
    }
    else if (a && b)
    {
        PyErr_SetString(PyExc_ValueError, "r_pow: x and y must have the same size");
    }
    Py_XDECREF(a);
    Py_XDECREF(b);
    return (PyObject *)r;
}

/* R: pf(q, df1, df2, lower.tail, log.p) and qf(p, ...); arrays already broadcast */
static PyObject *apply_f3(PyObject *args, const char *name,
                          void (*f)(const double *, const double *, const double *, ptrdiff_t, int, int, double *))
{
    PyObject *o0, *o1, *o2;
    int lower, logp;
    if (!PyArg_ParseTuple(args, "OOOpp", &o0, &o1, &o2, &lower, &logp))
    {
        return NULL;
    }
    PyArrayObject *a = as_double(o0), *b = as_double(o1), *c = as_double(o2), *r = NULL;
    if (a && b && c && PyArray_SIZE(a) == PyArray_SIZE(b) && PyArray_SIZE(a) == PyArray_SIZE(c))
    {
        r = new_like(a);
        if (r)
        {
            f(PyArray_DATA(a), PyArray_DATA(b), PyArray_DATA(c), PyArray_SIZE(a), lower, logp, PyArray_DATA(r));
        }
    }
    else if (a && b && c)
    {
        PyErr_Format(PyExc_ValueError, "%s: arguments must have the same size", name);
    }
    Py_XDECREF(a);
    Py_XDECREF(b);
    Py_XDECREF(c);
    return (PyObject *)r;
}

static PyObject *r_pf(PyObject *self, PyObject *args) { return apply_f3(args, "r_pf", edger_pf); }
static PyObject *r_qf(PyObject *self, PyObject *args) { return apply_f3(args, "r_qf", edger_qf); }

/* readr's double parser over a sequence of str: r_parse_dbl(fields) -> float64 array */
static PyObject *r_parse_dbl(PyObject *self, PyObject *args)
{
    PyObject *o;
    if (!PyArg_ParseTuple(args, "O", &o))
    {
        return NULL;
    }
    PyObject *seq = PySequence_Fast(o, "r_parse_dbl: a sequence of str is required");
    if (!seq)
    {
        return NULL;
    }
    npy_intp n = PySequence_Fast_GET_SIZE(seq);
    PyArrayObject *r = (PyArrayObject *)PyArray_SimpleNew(1, &n, NPY_DOUBLE);
    if (r)
    {
        double *y = PyArray_DATA(r);
        PyObject **items = PySequence_Fast_ITEMS(seq);
        for (npy_intp i = 0; i < n; i++)
        {
            Py_ssize_t len;
            const char *s = PyUnicode_AsUTF8AndSize(items[i], &len);
            if (!s)
            {
                Py_CLEAR(r);
                break;
            }
            y[i] = edger_parse_dbl(s, len);
        }
    }
    Py_DECREF(seq);
    return (PyObject *)r;
}

/* ------------------------------------------------------------------ */
/* reductions (long double accumulation as in R)                        */

/* R: sum(x, na.rm) */
static PyObject *r_sum(PyObject *self, PyObject *args)
{
    PyObject *o;
    int narm = 0;
    if (!PyArg_ParseTuple(args, "O|p", &o, &narm))
    {
        return NULL;
    }
    PyArrayObject *a = as_double(o);
    if (a == NULL)
    {
        return NULL;
    }
    double s = edger_sum(PyArray_DATA(a), PyArray_SIZE(a), narm);
    Py_DECREF(a);
    return PyFloat_FromDouble(s);
}

/* R: mean(x) */
static PyObject *r_mean(PyObject *self, PyObject *args)
{
    PyObject *o;
    if (!PyArg_ParseTuple(args, "O", &o))
    {
        return NULL;
    }
    PyArrayObject *a = as_double(o);
    if (a == NULL)
    {
        return NULL;
    }
    double s = edger_mean(PyArray_DATA(a), PyArray_SIZE(a));
    Py_DECREF(a);
    return PyFloat_FromDouble(s);
}

/* R: cumsum(x) */
static PyObject *r_cumsum(PyObject *self, PyObject *args) { return apply(args, edger_cumsum); }

/* R: colSums / colMeans (op 0/1) and rowSums / rowMeans (op 2/3) of a double
 * matrix; na.rm = TRUE (optional third argument) applies to the row ops */
static PyObject *r_colsum(PyObject *self, PyObject *args)
{
    PyObject *o;
    int op, narm = 0;
    if (!PyArg_ParseTuple(args, "Oi|p", &o, &op, &narm))
    {
        return NULL;
    }
    PyArrayObject *a = (PyArrayObject *)PyArray_FROMANY(o, NPY_DOUBLE, 2, 2, NPY_ARRAY_F_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST);
    if (a == NULL)
    {
        return NULL;
    }
    npy_intp n = PyArray_DIM(a, 0), p = PyArray_DIM(a, 1);
    npy_intp len = (op <= 1) ? p : n;
    PyObject *r = PyArray_ZEROS(1, &len, NPY_DOUBLE, 0);
    if (r)
    {
        int st = edger_colsums(PyArray_DATA(a), n, p, op, narm, DPTR(r));
        if (st != 0)
        {
            Py_CLEAR(r);
            if (st == EDGER_ENOMEM)
            {
                PyErr_NoMemory();
            }
            else
            {
                PyErr_Format(PyExc_ValueError, "r_colsum: invalid op %d", op);
            }
        }
    }
    Py_DECREF(a);
    return r;
}

/* R: rowsum(x, group, reorder=FALSE) of a double matrix; g holds 0-based group
 * indices (first-appearance order) */
static PyObject *r_rowsum(PyObject *self, PyObject *args)
{
    PyObject *ox, *og;
    int ng;
    if (!PyArg_ParseTuple(args, "OOi", &ox, &og, &ng))
    {
        return NULL;
    }
    PyArrayObject *a = (PyArrayObject *)PyArray_FROMANY(ox, NPY_DOUBLE, 2, 2, NPY_ARRAY_F_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST);
    PyArrayObject *g = (PyArrayObject *)PyArray_FROMANY(og, NPY_INT32, 1, 1, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST);
    PyObject *r = NULL;
    if (a && g)
    {
        npy_intp n = PyArray_DIM(a, 0), p = PyArray_DIM(a, 1);
        npy_intp dims[2] = {ng, p};
        r = PyArray_ZEROS(2, dims, NPY_DOUBLE, 1);
        if (r)
        {
            edger_rowsum(PyArray_DATA(a), n, p, PyArray_DATA(g), ng, DPTR(r));
        }
    }
    Py_XDECREF(a);
    Py_XDECREF(g);
    return r;
}

/* ------------------------------------------------------------------ */
/* optimize()                                                           */

typedef struct
{
    PyObject *f;
    int failed;   /* the Python objective raised */
} brent_py;

/* the objective for edger_optimize: f(x) of the Python callable; once it has
 * raised, every further call returns DBL_MAX and the error is reported after */
static double brent_py_call(double x, void *v)
{
    brent_py *b = v;
    if (b->failed)
    {
        return DBL_MAX;
    }
    PyObject *res = PyObject_CallFunction(b->f, "d", x);
    if (res == NULL)
    {
        b->failed = 1;
        return DBL_MAX;
    }
    double y = PyFloat_AsDouble(res);
    Py_DECREF(res);
    if (y == -1.0 && PyErr_Occurred())
    {
        b->failed = 1;
        return DBL_MAX;
    }
    return y;
}

/* R: optimize(f, c(lower, upper), tol)$minimum */
static PyObject *r_brent_fmin(PyObject *self, PyObject *args)
{
    double lower, upper, tol;
    brent_py b = {NULL, 0};
    int nwarn = 0;
    if (!PyArg_ParseTuple(args, "ddOd", &lower, &upper, &b.f, &tol))
    {
        return NULL;
    }
    double x = edger_optimize(lower, upper, brent_py_call, &b, tol, &nwarn);
    if (b.failed)
    {
        return NULL;
    }
    if (nwarn && PyErr_WarnEx(PyExc_RuntimeWarning, "NA/Inf replaced by maximum positive value", 1) < 0)
    {
        return NULL;
    }
    return PyFloat_FromDouble(x);
}

/* ------------------------------------------------------------------ */
/* lowess                                                               */

/* R: lowess(x, y, f, iter, delta)$y with x already sorted */
static PyObject *r_lowess(PyObject *self, PyObject *args)
{
    PyObject *ox, *oy;
    double f, delta;
    int iter;
    if (!PyArg_ParseTuple(args, "OOdid", &ox, &oy, &f, &iter, &delta))
    {
        return NULL;
    }
    PyArrayObject *x = (PyArrayObject *)PyArray_FROMANY(ox, NPY_DOUBLE, 1, 1, NPY_ARRAY_CARRAY | NPY_ARRAY_ENSURECOPY);
    PyArrayObject *y = (PyArrayObject *)PyArray_FROMANY(oy, NPY_DOUBLE, 1, 1, NPY_ARRAY_CARRAY | NPY_ARRAY_ENSURECOPY);
    PyObject *r = NULL;
    if (x && y && PyArray_SIZE(x) == PyArray_SIZE(y))
    {
        npy_intp n = PyArray_SIZE(x);
        r = PyArray_ZEROS(1, &n, NPY_DOUBLE, 0);
        if (r && edger_lowess(PyArray_DATA(x), PyArray_DATA(y), (int)n, f, iter, delta, DPTR(r)) != 0)
        {
            Py_CLEAR(r);
            PyErr_NoMemory();
        }
    }
    else if (x && y)
    {
        PyErr_SetString(PyExc_ValueError, "r_lowess: x and y must have the same size");
    }
    Py_XDECREF(x);
    Py_XDECREF(y);
    return r;
}

/* limma .Call("weighted_lowess", x, y, w, span, iter, delta): (fitted, weights) */
static PyObject *r_weighted_lowess(PyObject *self, PyObject *args)
{
    PyObject *ox, *oy, *ow;
    double span, delta;
    int iter;
    if (!PyArg_ParseTuple(args, "OOOdid", &ox, &oy, &ow, &span, &iter, &delta))
    {
        return NULL;
    }
    PyArrayObject *x = as_double(ox), *y = as_double(oy), *w = as_double(ow);
    PyObject *fit = NULL, *rob = NULL, *ans = NULL;
    if (x && y && w)
    {
        npy_intp n = PyArray_SIZE(x);
        fit = PyArray_ZEROS(1, &n, NPY_DOUBLE, 0);
        rob = PyArray_ZEROS(1, &n, NPY_DOUBLE, 0);
        if (fit && rob)
        {
            edger_weighted_lowess(PyArray_DATA(x), PyArray_DATA(y), PyArray_DATA(w), (int)n, span, iter, delta,
                                  DPTR(fit), DPTR(rob));
            ans = Py_BuildValue("(OO)", fit, rob);
        }
    }
    Py_XDECREF(fit);
    Py_XDECREF(rob);
    Py_XDECREF(x);
    Py_XDECREF(y);
    Py_XDECREF(w);
    return ans;
}

/* ------------------------------------------------------------------ */
/* LINPACK QR and BLAS                                                  */

/* R: qr(x, tol)  (qr.default, LAPACK = FALSE): dict(qr, rank, qraux, pivot) */
static PyObject *r_qr(PyObject *self, PyObject *args)
{
    PyObject *ox;
    double tol;
    if (!PyArg_ParseTuple(args, "Od", &ox, &tol))
    {
        return NULL;
    }
    PyArrayObject *x = (PyArrayObject *)PyArray_FROMANY(ox, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY | NPY_ARRAY_ENSURECOPY | NPY_ARRAY_FORCECAST);
    if (x == NULL)
    {
        return NULL;
    }
    int n = (int)PyArray_DIM(x, 0), p = (int)PyArray_DIM(x, 1), rank = 0;
    npy_intp np = p;
    PyObject *qraux = PyArray_ZEROS(1, &np, NPY_DOUBLE, 0);
    PyObject *pivot = PyArray_ZEROS(1, &np, NPY_INT32, 0);
    PyObject *ans = NULL;
    if (qraux && pivot)
    {
        if (edger_qr(PyArray_DATA(x), n, p, tol, &rank, DPTR(qraux), IPTR(pivot)) == 0)
        {
            ans = Py_BuildValue("{s:O,s:i,s:O,s:O}", "qr", x, "rank", rank, "qraux", qraux, "pivot", pivot);
        }
        else
        {
            PyErr_NoMemory();
        }
    }
    Py_DECREF(x);
    Py_XDECREF(qraux);
    Py_XDECREF(pivot);
    return ans;
}

/* R: qr.qty / qr.qy (transpose = 1 / 0) */
static PyObject *r_qr_qy(PyObject *self, PyObject *args)
{
    PyObject *oqr, *oqraux, *oy;
    int k, transpose;
    if (!PyArg_ParseTuple(args, "OOiOp", &oqr, &oqraux, &k, &oy, &transpose))
    {
        return NULL;
    }
    PyArrayObject *qr = (PyArrayObject *)PyArray_FROMANY(oqr, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY | NPY_ARRAY_ENSURECOPY);
    PyArrayObject *qraux = (PyArrayObject *)PyArray_FROMANY(oqraux, NPY_DOUBLE, 1, 1, NPY_ARRAY_CARRAY | NPY_ARRAY_ENSURECOPY);
    PyArrayObject *y = (PyArrayObject *)PyArray_FROMANY(oy, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY | NPY_ARRAY_ENSURECOPY | NPY_ARRAY_FORCECAST);
    PyObject *ans = NULL;
    if (qr && qraux && y)
    {
        int n = (int)PyArray_DIM(qr, 0), ny = (int)PyArray_DIM(y, 1);
        ans = PyArray_NewCopy(y, NPY_FORTRANORDER);
        if (ans)
        {
            edger_qr_qy(PyArray_DATA(qr), n, k, PyArray_DATA(qraux), PyArray_DATA(y), ny, transpose, DPTR(ans));
        }
    }
    Py_XDECREF(qr);
    Py_XDECREF(qraux);
    Py_XDECREF(y);
    return ans;
}

/* R: backsolve(r, b, k, upper.tri, transpose) */
static PyObject *r_backsolve(PyObject *self, PyObject *args)
{
    PyObject *or_, *ob;
    int k, upper, trans;
    if (!PyArg_ParseTuple(args, "OOipp", &or_, &ob, &k, &upper, &trans))
    {
        return NULL;
    }
    PyArrayObject *r = (PyArrayObject *)PyArray_FROMANY(or_, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY_RO | NPY_ARRAY_FORCECAST);
    PyArrayObject *b = (PyArrayObject *)PyArray_FROMANY(ob, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY_RO | NPY_ARRAY_FORCECAST);
    PyObject *ans = NULL;
    if (r && b)
    {
        int ncb = (int)PyArray_DIM(b, 1);
        npy_intp dims[2] = {k, ncb};
        ans = PyArray_ZEROS(2, dims, NPY_DOUBLE, 1);
        if (ans)
        {
            int i = edger_backsolve(PyArray_DATA(r), (int)PyArray_DIM(r, 0), PyArray_DATA(b), (int)PyArray_DIM(b, 0),
                                    ncb, k, upper, trans, DPTR(ans));
            if (i > 0)
            {
                Py_CLEAR(ans);
                PyErr_Format(PyExc_ValueError, "singular matrix in 'backsolve'. First zero in diagonal [%d]", i);
            }
        }
    }
    Py_XDECREF(r);
    Py_XDECREF(b);
    return ans;
}

/* R: x %*% y with options(matprod="default") */
static PyObject *r_matprod(PyObject *self, PyObject *args)
{
    PyObject *ox, *oy;
    if (!PyArg_ParseTuple(args, "OO", &ox, &oy))
    {
        return NULL;
    }
    PyArrayObject *a = (PyArrayObject *)PyArray_FROMANY(ox, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY_RO | NPY_ARRAY_FORCECAST);
    PyArrayObject *b = (PyArrayObject *)PyArray_FROMANY(oy, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY_RO | NPY_ARRAY_FORCECAST);
    PyObject *ans = NULL;
    if (a && b)
    {
        int nrx = (int)PyArray_DIM(a, 0), ncx = (int)PyArray_DIM(a, 1);
        int nry = (int)PyArray_DIM(b, 0), ncy = (int)PyArray_DIM(b, 1);
        if (ncx != nry)
        {
            PyErr_SetString(PyExc_ValueError, "non-conformable arguments");
        }
        else
        {
            npy_intp dims[2] = {nrx, ncy};
            ans = PyArray_ZEROS(2, dims, NPY_DOUBLE, 1);
            if (ans)
            {
                edger_matprod(PyArray_DATA(a), nrx, ncx, PyArray_DATA(b), nry, ncy, DPTR(ans));
            }
        }
    }
    Py_XDECREF(a);
    Py_XDECREF(b);
    return ans;
}

/* stats C_Cdqrls(x, y, tol, FALSE) used by lm.wfit: y is a vector */
static PyObject *r_cdqrls(PyObject *self, PyObject *args)
{
    PyObject *ox, *oy;
    double tol;
    if (!PyArg_ParseTuple(args, "OOd", &ox, &oy, &tol))
    {
        return NULL;
    }
    PyArrayObject *qr = (PyArrayObject *)PyArray_FROMANY(ox, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY | NPY_ARRAY_ENSURECOPY | NPY_ARRAY_FORCECAST);
    PyArrayObject *y = (PyArrayObject *)PyArray_FROMANY(oy, NPY_DOUBLE, 1, 1, NPY_ARRAY_CARRAY | NPY_ARRAY_ENSURECOPY | NPY_ARRAY_FORCECAST);
    PyObject *ans = NULL;
    if (qr && y && PyArray_DIM(qr, 0) != PyArray_SIZE(y))
    {
        PyErr_SetString(PyExc_ValueError, "r_cdqrls: y must have one value per row of x");
    }
    else if (qr && y)
    {
        int n = (int)PyArray_DIM(qr, 0), p = (int)PyArray_DIM(qr, 1), rank = 0, pivoted = 0;
        npy_intp np = p, nn = n;
        PyObject *coef = PyArray_ZEROS(1, &np, NPY_DOUBLE, 0);
        PyObject *resid = PyArray_ZEROS(1, &nn, NPY_DOUBLE, 0);
        PyObject *eff = PyArray_ZEROS(1, &nn, NPY_DOUBLE, 0);
        PyObject *pivot = PyArray_ZEROS(1, &np, NPY_INT32, 0);
        PyObject *qraux = PyArray_ZEROS(1, &np, NPY_DOUBLE, 0);
        if (coef && resid && eff && pivot && qraux)
        {
            if (edger_cdqrls(PyArray_DATA(qr), n, p, PyArray_DATA(y), tol, DPTR(coef), DPTR(resid), DPTR(eff), &rank,
                             IPTR(pivot), DPTR(qraux), &pivoted) == 0)
            {
                ans = Py_BuildValue("{s:O,s:O,s:O,s:O,s:i,s:O,s:O,s:d,s:O}", "qr", qr, "coefficients", coef,
                                    "residuals", resid, "effects", eff, "rank", rank, "pivot", pivot, "qraux", qraux,
                                    "tol", tol, "pivoted", pivoted ? Py_True : Py_False);
            }
            else
            {
                PyErr_NoMemory();
            }
        }
        Py_XDECREF(coef);
        Py_XDECREF(resid);
        Py_XDECREF(eff);
        Py_XDECREF(pivot);
        Py_XDECREF(qraux);
    }
    Py_XDECREF(qr);
    Py_XDECREF(y);
    return ans;
}

/* ------------------------------------------------------------------ */
/* eigen, partial sort, axis ticks                                      */

/* R: La_rs(x, only.values = FALSE), the symmetric branch of eigen(); values
 * come back ascending, eigen() reverses values and vectors in R code
 * (_r.eigen_symmetric) */
static PyObject *r_la_rs(PyObject *self, PyObject *args)
{
    PyObject *ox;
    if (!PyArg_ParseTuple(args, "O", &ox))
    {
        return NULL;
    }
    PyArrayObject *x = (PyArrayObject *)PyArray_FROMANY(ox, NPY_DOUBLE, 2, 2, NPY_ARRAY_FARRAY | NPY_ARRAY_ENSURECOPY | NPY_ARRAY_FORCECAST);
    if (x == NULL)
    {
        return NULL;
    }
    int n = (int)PyArray_DIM(x, 0);
    if (n != (int)PyArray_DIM(x, 1))
    {
        Py_DECREF(x);
        PyErr_SetString(PyExc_ValueError, "'x' must be a square numeric matrix");
        return NULL;
    }
    npy_intp nv = n, dims[2] = {n, n};
    PyObject *values = PyArray_ZEROS(1, &nv, NPY_DOUBLE, 0);
    PyObject *vectors = PyArray_ZEROS(2, dims, NPY_DOUBLE, 1);
    PyObject *ans = NULL;
    if (values && vectors)
    {
        int st = edger_la_rs(PyArray_DATA(x), n, DPTR(values), DPTR(vectors));
        if (st == EDGER_ENOMEM)
        {
            PyErr_NoMemory();
        }
        else if (st != 0)
        {
            PyErr_Format(PyExc_RuntimeError, "error code %d from Lapack routine '%s'", st, "dsyevr");
        }
        else
        {
            ans = Py_BuildValue("{s:O,s:O}", "values", values, "vectors", vectors);
        }
    }
    Py_DECREF(x);
    Py_XDECREF(values);
    Py_XDECREF(vectors);
    return ans;
}

/* R: sort.int(x, partial = k) for a double vector without NAs and one 1-based
 * index k, on a copy */
static PyObject *r_psort(PyObject *self, PyObject *args)
{
    PyObject *ox;
    int k;
    if (!PyArg_ParseTuple(args, "Oi", &ox, &k))
    {
        return NULL;
    }
    PyArrayObject *x = (PyArrayObject *)PyArray_FROMANY(ox, NPY_DOUBLE, 1, 1, NPY_ARRAY_CARRAY | NPY_ARRAY_ENSURECOPY | NPY_ARRAY_FORCECAST);
    if (x == NULL)
    {
        return NULL;
    }
    if (edger_psort(PyArray_DATA(x), (int)PyArray_DIM(x, 0), k) != 0)
    {
        Py_DECREF(x);
        PyErr_Format(PyExc_ValueError, "'partial' index %d outside bounds", k);
        return NULL;
    }
    return (PyObject *)x;
}

/* The default axis of a base-graphics plot for data range (min, max) and axis
 * style 'r' or 'i': dict(usr, axp, at) as par("usr"), par("xaxp"), axTicks() */
static PyObject *r_axis_ticks(PyObject *self, PyObject *args)
{
    double min, max, usr[2], axp[3];
    int style;
    if (!PyArg_ParseTuple(args, "ddC", &min, &max, &style))
    {
        return NULL;
    }
    int m = edger_axis_ticks(min, max, style, usr, axp, NULL, 0);
    if (m == EDGER_EARG)
    {
        PyErr_Format(PyExc_ValueError, "axis style \"%c\" unimplemented", style);
        return NULL;
    }
    npy_intp len = m;
    PyObject *at = PyArray_ZEROS(1, &len, NPY_DOUBLE, 0);
    if (at == NULL)
    {
        return NULL;
    }
    edger_axis_ticks(min, max, style, usr, axp, DPTR(at), m);
    PyObject *ans = Py_BuildValue("{s:(dd),s:(ddi),s:O}", "usr", usr[0], usr[1], "axp", axp[0], axp[1], (int)axp[2],
                                  "at", at);
    Py_DECREF(at);
    return ans;
}

/* ------------------------------------------------------------------ */

PyMethodDef rcompat_methods[] = {
    {"r_log", r_log, METH_VARARGS, "R log(x)"},
    {"r_log2", r_log2, METH_VARARGS, "R log2(x)"},
    {"r_log10", r_log10, METH_VARARGS, "R log10(x)"},
    {"r_exp", r_exp, METH_VARARGS, "R exp(x)"},
    {"r_log1p", r_log1p, METH_VARARGS, "R log1p(x)"},
    {"r_sqrt", r_sqrt, METH_VARARGS, "R sqrt(x)"},
    {"r_lgamma", r_lgamma, METH_VARARGS, "R lgamma(x) (nmath lgammafn)"},
    {"r_trigamma", r_trigamma, METH_VARARGS, "R trigamma(x)"},
    {"r_pow", r_pow, METH_VARARGS, "R x^y (R_POW)"},
    {"r_pf", r_pf, METH_VARARGS, "R pf(q, df1, df2, lower.tail, log.p)"},
    {"r_qf", r_qf, METH_VARARGS, "R qf(p, df1, df2, lower.tail, log.p)"},
    {"r_parse_dbl", r_parse_dbl, METH_VARARGS, "readr::read_tsv double parser (BSD strtod) over str fields"},
    {"r_sum", r_sum, METH_VARARGS, "R sum(x, na.rm)"},
    {"r_mean", r_mean, METH_VARARGS, "R mean(x)"},
    {"r_cumsum", r_cumsum, METH_VARARGS, "R cumsum(x)"},
    {"r_colsum", r_colsum, METH_VARARGS, "R colSums/colMeans/rowSums/rowMeans (op 0..3)"},
    {"r_rowsum", r_rowsum, METH_VARARGS, "R rowsum(x, group, reorder=FALSE) with group indices"},
    {"r_brent_fmin", r_brent_fmin, METH_VARARGS, "R optimize(f, c(lower, upper), tol)$minimum"},
    {"r_lowess", r_lowess, METH_VARARGS, "R lowess fitted values for sorted x (edgeR lowess.f)"},
    {"r_weighted_lowess", r_weighted_lowess, METH_VARARGS, "limma weighted_lowess"},
    {"r_qr", r_qr, METH_VARARGS, "R qr(x, tol) via LINPACK dqrdc2"},
    {"r_qr_qy", r_qr_qy, METH_VARARGS, "R qr.qty / qr.qy"},
    {"r_backsolve", r_backsolve, METH_VARARGS, "R backsolve(r, b, k, upper.tri, transpose)"},
    {"r_matprod", r_matprod, METH_VARARGS, "R x %*% y"},
    {"r_cdqrls", r_cdqrls, METH_VARARGS, "stats C_Cdqrls(x, y, tol)"},
    {"r_la_rs", r_la_rs, METH_VARARGS, "R La_rs(x): symmetric eigen via LAPACK dsyevr (ascending)"},
    {"r_psort", r_psort, METH_VARARGS, "R sort.int(x, partial = k) via rPsort2"},
    {"r_axis_ticks", r_axis_ticks, METH_VARARGS, "R par(usr), par(xaxp), axTicks for a data range (GScale, GEPretty)"},
    {NULL, NULL, 0, NULL},
};

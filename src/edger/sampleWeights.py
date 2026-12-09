"""sampleWeights (R: sampleWeights.R)."""

import numpy as np

from . import _C
from .classes import DGEBIN, DGEGLM
from .helpers import compressDispersions, compressWeights, design_matrix, makeCompressedMatrix, mat


def sampleWeights(glmfit):
    """Empirical Sample Quality Weights

    Estimate relative quality weights for each sample from the unit deviances and unit residual df
    output by ``glmQLFit``.

    Parameters
    ----------
    glmfit : DGEGLM or DGEBIN
        A fit from ``glmQLFit`` (a ``DGEGLM``) or from ``binQLFit`` (a ``DGEBIN``). The number of
        OpenMP threads is taken from ``glmfit["nthreads"]``.

    Returns
    -------
    CompressedMatrix
        The same dimensions as ``glmfit["counts"]``, holding the per-sample weights repeated across
        all genes (by row). The per-sample weights are the distinct column values.

    Notes
    -----
    Estimates an empirical quality weight for each sample from the matrix of adjusted unit deviances
    and adjusted unit df from ``glmQLFit`` (a ``DGEGLM`` object) or ``binQLFit`` (a ``DGEBIN``
    object), both with ``legacy=False``. The quasi-dispersion of each observation is assumed to be
    equal to ``s2_g / w_i``.

    The returned sample weights can be entered directly as the ``weights`` of the DGEList for
    subsequent ``glmQLFit`` or ``binQLFit`` fits.

    This function is analogous to ``arrayWeights`` in the limma package.

    R documentation by Gordon Smyth; adapted for edger.
    """
    if not isinstance(glmfit, (DGEGLM, DGEBIN)):
        raise TypeError("glmfit must be a DGEGLM or DGEBIN object")

    # shared setup
    ym = mat(glmfit["counts"])
    weights = compressWeights(ym, glmfit.get("weights"))
    X, _, _ = design_matrix(glmfit["design"], ym.shape[1])
    nthreads = int(glmfit.get("nthreads") or 1)

    if isinstance(glmfit, DGEGLM):
        # check new QL pipeline
        if glmfit.get("average.ql.dispersion") is None:
            raise ValueError("Please run glmQLFit with legacy=FALSE first")
        # negative-binomial pipeline: the adjusted unit deviance/df and the relative sample-weight reduction
        # (using the prior s2, floored at 1) in a single C call returning the per-sample weights
        dispersion_mat = compressDispersions(ym, glmfit["dispersion"])
        w = _C.sample_weights(ym, mat(glmfit["fitted.values"]), X, dispersion_mat.to_c(),
                              float(np.asarray(glmfit["average.ql.dispersion"]).ravel()[0]), weights.to_c(),
                              np.atleast_1d(np.asarray(glmfit["s2.prior"], dtype=np.float64)), nthreads)
    else:
        # binomial pipeline: the C call takes the raw counts and counts2; coverage, proportion and scaled weights
        # are derived inside C, and the sample-weight reduction (s2=1) is folded into the same call
        w = _C.sample_weights_bin(ym, mat(glmfit["counts2"]), mat(glmfit["fitted.values"]), X, weights.to_c(),
                                  nthreads)

    # return the per-sample weights as a CompressedMatrix repeated across genes
    return makeCompressedMatrix(w, ym.shape, byrow=True)

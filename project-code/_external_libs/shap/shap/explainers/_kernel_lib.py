"""
Pure Python implementation of _kernel_lib functions.
This replaces the Cython version (_kernel_lib.pyx) to avoid compilation requirements.
"""

import numpy as np


def _exp_val(nsamples_run, nsamples_added, D, N, weights, y, ey):
    """
    Compute expected values for SHAP kernel explainer.

    This is a pure Python/NumPy implementation of the Cython function.
    It's slightly slower but doesn't require compilation.

    Args:
        nsamples_run: Number of samples already processed
        nsamples_added: Total number of samples to process
        D: Number of output dimensions
        N: Number of data points
        weights: Weight array of shape (N,)
        y: Output values array of shape (nsamples_added * N, D)
        ey: Expected values array of shape (nsamples_added, D) - modified in place

    Returns:
        Tuple of (ey, nsamples_run) where ey is the updated expected values
    """
    # Ensure arrays are contiguous and correct dtype
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ey = np.asarray(ey, dtype=np.float64)

    for i in range(nsamples_run, nsamples_added):
        # Compute weighted sum: ey[i, :] = sum(y[i*N + j, :] * weights[j] for j in range(N))
        y_slice = y[i * N : (i + 1) * N, :]  # Shape: (N, D)
        ey[i, :] = np.dot(weights, y_slice)  # Vectorized weighted sum

    nsamples_run = nsamples_added
    return ey, nsamples_run

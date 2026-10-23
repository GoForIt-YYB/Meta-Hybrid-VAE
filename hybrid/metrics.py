import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cross_decomposition import CCA


def mean_corr_coef(x, y):
    """Strong MCC: absolute Pearson correlations between the columns of x and y [n, d], matched one to one (Hungarian
    algorithm) and averaged; a constant column correlates with nothing (0)."""
    d = x.shape[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        cc = np.nan_to_num(np.abs(np.corrcoef(x, y, rowvar=False)[:d, d:]))
    return float(cc[linear_sum_assignment(-cc)].mean())


def weak_mcc(x, y, n_components=2):
    """Weak MCC: the strong MCC of the first n_components canonical variates of x and y (identifiability up to a linear
    map)."""
    cca = CCA(n_components=n_components, max_iter=5000)
    cca.fit(x, y)
    u, v = cca.transform(x, y)
    return mean_corr_coef(u, v)

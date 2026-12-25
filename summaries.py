"""The numbers in the sampling figures: median, standard deviation and skewness of the largest eigenvalue.

samples.npz holds the largest eigenvalue of every sample, one array per run; runs with the same model and k
are pooled.
The median is printed minus u_K(tau) at tau = -log log 2, the median of the limit law.
"""
import os
import re
from math import log, pi, sqrt

import numpy as np

from model import kappa_lim

DIM = {"cp1": 1, "cp2": 2, "p2": 2, "p3": 3}


def u_k(K, n, tau):
    a = 2 ** (n - 1)
    L = log(K)
    return sqrt(L / a) + ((n - 0.5) * log(L) + log(kappa_lim(n) / (2 * sqrt(pi))) + tau) / (2 * sqrt(a * L))


def pooled(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples.npz")):
    z = np.load(path)
    runs = {}
    for name in z.files:
        if name.startswith("K__"):
            continue
        model, k = re.match(r"(\w+?)_k(\d+)", name).groups()
        runs.setdefault((model, int(k)), ([], int(z["K__" + name])))[0].append(z[name])
    return {key: (np.concatenate(top), K) for key, (top, K) in runs.items()}


def main():
    print("model k K samples median_minus_uK sd skewness")
    for (model, k), (top, K) in sorted(pooled().items()):
        d = top - top.mean()
        skew = np.mean(d ** 3) / np.mean(d ** 2) ** 1.5
        print(model, k, K, len(top), "%.4f %.4f %.3f" % (np.median(top) - u_k(K, DIM[model], -log(log(2))), top.std(), skew))


if __name__ == "__main__":
    main()

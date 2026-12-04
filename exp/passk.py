# Unbiased pass@k (Chen et al. 2021): 1 - C(n-c, k) / C(n, k) per task, averaged over tasks.
from math import comb


def pass_at_k(n, c, k):
    return 1 - comb(n - c, k) / comb(n, k)


def mean_pass_at_k(n, counts, k):
    return sum(pass_at_k(n, c, k) for c in counts) / len(counts)

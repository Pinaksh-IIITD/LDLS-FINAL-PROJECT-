# pass@k against a brute-force count over all k-subsets of n samples.
from itertools import combinations

from passk import mean_pass_at_k, pass_at_k


def brute(n, c, k):
    samples = [1] * c + [0] * (n - c)
    subsets = list(combinations(range(n), k))
    return sum(any(samples[i] for i in s) for s in subsets) / len(subsets)


def test_matches_brute_force():
    for n in range(1, 9):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert abs(pass_at_k(n, c, k) - brute(n, c, k)) < 1e-12


def test_pass_at_1_is_fraction_correct():
    assert abs(pass_at_k(16, 5, 1) - 5 / 16) < 1e-12


def test_mean_over_tasks():
    assert abs(mean_pass_at_k(16, [0, 16], 8) - 0.5) < 1e-12

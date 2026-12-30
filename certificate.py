"""Independent rational check of the tray counterexample. Standard library."""
from fractions import Fraction as F
from functools import lru_cache
import json
from math import comb

BASE = F(169, 144)


def exact_score(policy, fp):
    """Backward recursion in centiseconds and thousandths of a reward."""
    def one(support, receipt):
        cap = 1000 - receipt if receipt <= 600 else -750
        if policy == "C":
            return cap

        @lru_cache(None)
        def step(t, previous):
            if t > 600 or (policy == "H" and t >= receipt):
                return cap if policy == "H" else -750
            p = fp if t < support else F(19, 20)
            yes = (1000 if t >= support else -5000) - t
            if policy == "H" and not previous:
                yes = step(t + 20, True)
            return p * yes + (1 - p) * step(t + 20, False)

        return step(140 if policy == "J" else 180, False)

    total = F()
    for s, r in zip((134, 136, 134, 138), (142, 146, 140, 144)):
        total += one(s, r) + one(s + 260, r + 260) + one(s, r + 200) + one(999, 999)
    return total / 16000


def clean_and_fast(fp):
    return (1 - fp) ** 148 * sum(comb(11+j, j) * F(19, 20)**12 * F(1, 20)**j
                                for j in range(11))


def not_j_bound(fp, n=240):
    p = clean_and_fast(fp)
    return sum(((1-p) * BASE**(2*d) + p * BASE**(-2*d))**n for d in (1, 2))


def report():
    rows = {}
    for fp in (F(1, 1000), F(1, 10000), F(7, 20000)):
        means = {x: exact_score(x, fp) for x in "JCH"}
        best = max(means, key=means.get)
        upper = not_j_bound(fp)
        if fp == F(1, 1000):
            if not (best == "H" and upper < F(581, 10**24)
                    and means["H"] - means["J"] > F(2977, 100000)):
                raise AssertionError("baseline certificate failed")
        elif best != "J":
            raise AssertionError("alternate reference policy changed")
        rows[str(fp)] = dict(exact_means={x: str(y) for x, y in means.items()},
                             means={x: float(y) for x, y in means.items()},
                             best=best, J_strict_lower=float(clean_and_fast(fp)),
                             J_strict_upper=float((1-fp)**148),
                             not_J_upper_approx=float(upper))
    return rows


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))

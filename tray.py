"""Synthetic J, C, H ballots on 16 fixed tray clocks.

Clock inputs and sensor assumptions come from rbajaj5/neural-hanzi,
revision c0c4c4452825d9ff2937e972faf259677f62ae9f, examples/aei_population
and examples/tray_handoff/evidence/summary.json (queue_aware episodes).
Times are centiseconds from issue. One score unit is 0.001 reward.
"""

from collections import Counter
from functools import lru_cache
from math import comb, fsum
from operator import index

import numpy as np


# Each seed supplies a timely, late grasp, late receipt and missed grasp clock.
# A missing event uses a sentinel strictly beyond the 6 second deadline.
CLOCKS = tuple(
    clock
    for support, receipt in ((134, 142), (136, 146), (134, 140), (138, 144))
    for clock in ((support, receipt), (support + 260, receipt + 260),
                  (support, receipt + 200), (999, 999))
)


def _probability(fp):
    fp = float(fp)
    if not 0 <= fp <= 1:
        raise ValueError("false-positive probability outside [0, 1]")
    return fp


def _pmf(policy, support, receipt, fp):
    """First-release distribution. A receipt takes priority on the same tick."""
    if policy == "J":
        receipt = 999
    fallback = 1000 - receipt if receipt <= 600 else -750
    if policy == "C":
        return ((fallback, 1.0),)

    # Unreleased probability indexed by the current positive streak length.
    need = 1 if policy == "J" else 2
    live = [1.0] + [0.0] * (need - 1)
    law = Counter()
    for t in range(140 if need == 1 else 180, min(receipt, 601), 20):
        p = fp if t < support else 0.95
        reward = (-5000 if t < support else 1000) - t
        law[reward] += live[-1] * p
        live = [sum(live) * (1 - p)] + [mass * p for mass in live[:-1]]
    law[fallback] += sum(live)
    return tuple(sorted((x, p) for x, p in law.items() if p > 0))


@lru_cache(maxsize=32)
def _groups(fp):
    """Group clocks with identical score laws, keeping independent draws."""
    groups = []
    for col, policy in enumerate("JCH"):
        laws = Counter(_pmf(policy, s, r, fp) for s, r in CLOCKS)
        for law, n in laws.items():
            values, masses = zip(*law)
            total = fsum(masses)
            if abs(total - 1) > 1e-12:
                raise ArithmeticError("invalid probability mass")
            # Last bin absorbs roundoff in NumPy's multinomial sampler.
            order = np.argsort(masses, kind="stable")
            groups.append((col, n, np.array(values, dtype=np.int64)[order],
                           np.array(masses)[order] / total))
    return groups


def expected(fp):
    """Mean reward per attempt in J, C, H order, integrating all sensor noise."""
    means = np.zeros(3)
    for col, n, values, probs in _groups(_probability(fp)):
        means[col] += n * (values @ probs)
    return means / (1000 * len(CLOCKS))


def ballot_scores(fp, repeats, size, rng):
    """Draw independent voter totals (size, 3), with independent policy sensors.

    One row sums 'repeats' balanced 16-clock panels. Divide by 16000*repeats
    for mean rewards. Integer totals preserve exact ties for the caller.
    """
    repeats, size = index(repeats), index(size)
    if not 1 <= repeats <= np.iinfo(np.int64).max // (5600 * len(CLOCKS)):
        raise ValueError("repeats must be positive and totals must fit int64")
    if size < 0:
        raise ValueError("negative size")
    scores = np.zeros((size, 3), dtype=np.int64)
    for col, n, values, probs in _groups(_probability(fp)):
        if len(values) == 1:
            scores[:, col] += n * repeats * int(values[0])
            continue
        for start in range(0, size, 16384):
            block = scores[start:start + 16384, col]
            block += rng.multinomial(n * repeats, probs, size=len(block)) @ values
    return scores


def strict_top_bounds(fp):
    """Bounds on P(J strictly first) for ONE panel, evaluated in float.

    J checks 13 times before each late grasp and 24 times per failed grasp.
    Any early release loses to C. Given none, at most 10 total supported
    misses before the 12 successes implies all finish by the deadline and
    hold at most 29.2 s on successful clocks, beating even H's best 29.72 s.
    The sum is the negative binomial probability of this sufficient event.
    """
    clean = (1 - _probability(fp)) ** 148
    fast = fsum(comb(11 + k, k) * 0.95**12 * 0.05**k for k in range(11))
    return clean * fast, clean

"""Finite, exact cross-checks of learner.Model on three-item profiles."""

from collections import Counter, deque
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations
import json

from learner import Model


Q = Fraction(25, 16)
ORDERS = tuple(permutations(range(3)))
TYPES = range(len(ORDERS))
LIMIT = 8


def kendall(left, right):
    return sum(right.index(i) > right.index(j) for i, j in combinations(left, 2))


DISTANCES = tuple(tuple(kendall(s, t) for t in ORDERS) for s in ORDERS)


def histograms(limit):
    for size in range(limit + 1):
        for items in combinations_with_replacement(TYPES, size):
            yield tuple(items.count(i) for i in TYPES)


def costs(hist):
    return tuple(sum(n * d for n, d in zip(hist, row)) for row in DISTANCES)


def edit(hist, i, step):
    return hist[:i] + (hist[i] + step,) + hist[i + 1:]


def distances_to_ties():
    """Breadth-first search, independent of the cost-gap radius formula.

    For n <= 8, deleting every ballot reaches a tie in <= 8 steps.
    No path of that length from such a profile can visit n > 16.
    """
    distance = {}
    for hist in histograms(2 * LIMIT):
        c = costs(hist)
        if c.count(min(c)) > 1:
            distance[hist] = 0
    queue = deque(distance)
    while queue:
        hist = queue.popleft()
        depth = distance[hist]
        if depth == LIMIT:
            continue
        size = sum(hist)
        for i in TYPES:
            for step in (-1, 1):
                if hist[i] + step < 0 or size + step > 2 * LIMIT:
                    continue
                neighbor = edit(hist, i, step)
                if neighbor not in distance:
                    distance[neighbor] = depth + 1
                    queue.append(neighbor)
    return distance


def brute_law(c):
    weights = tuple(Q ** (-score) for score in c)
    total = sum(weights)
    return tuple(w / total for w in weights)


def check_profile(hist, radius):
    votes = [ORDERS[i] for i in TYPES for _ in range(hist[i])]
    model = Model(3, votes, Q)
    law = tuple(model.probability(s) for s in ORDERS)
    c = costs(hist)
    if law != brute_law(c) or sum(law) != 1 or min(law) <= 0:
        raise AssertionError(("ranking law", hist, law, c))
    observed, bound = model.certificate()
    if observed != radius:
        raise AssertionError(("graph distance", hist, observed, radius))

    winners = [i for i in TYPES if c[i] == min(c)]
    h = len(winners)
    if h > 1:
        reference = h / (h + (len(ORDERS) - h) / Q)
    else:
        # Enumerate the rivals directly instead of using Mahonian numbers.
        s = winners[0]
        denominator = Fraction(1)
        for t in TYPES:
            if t == s:
                continue
            d = DISTANCES[s][t]
            floor = (radius - 1) * d + 1
            floor += (len(votes) * d - floor) % 2
            gap = c[t] - c[s]
            if gap < floor or (gap - floor) % 2:
                raise AssertionError(("parity", hist, s, t, gap, floor))
            denominator += Q ** (-floor)
        reference = 1 / denominator
    mass = sum(law[i] for i in winners)
    if not reference <= bound <= mass:
        raise AssertionError(("optimum mass bound", hist, reference, bound, mass))
    return law


def audit():
    graph = distances_to_ties()
    laws = {hist: check_profile(hist, graph[hist]) for hist in histograms(LIMIT)}
    radii = Counter(graph[hist] for hist in laws)
    cap = Q ** 3
    peak = Fraction(0)
    witness = None
    edges = 0
    for hist, before in laws.items():
        if sum(hist) == LIMIT:
            continue
        for i in TYPES:
            after = laws[edit(hist, i, 1)]
            edges += 1
            for j, (p, r) in enumerate(zip(before, after)):
                if p > cap * r or r > cap * p:
                    raise AssertionError(("privacy ratio", hist, i, j, p, r))
                ratio = max(p, r) / min(p, r)
                if ratio > peak:
                    peak = ratio
                    witness = {
                        "counts_lexicographic": hist,
                        "added": ORDERS[i],
                        "output": ORDERS[j],
                        "larger_probability": "before" if p > r else "after",
                    }
    if (len(laws), radii[0], edges) != (3003, 771, 10296):
        raise AssertionError(("coverage", len(laws), radii, edges))
    return {
        "q": str(Q),
        "profiles": len(laws),
        "radius_counts": dict(sorted(radii.items())),
        "ranking_probabilities": len(laws) * len(ORDERS),
        "additions": edges,
        "directional_inequalities": 2 * edges * len(ORDERS),
        "max_ratio": str(peak),
        "ratio_cap": str(cap),
        "witness": witness,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))

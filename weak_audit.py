"""Enumerate weak ballots including complete indifference at both applied bases."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations, product
import json

from learner import Model


def check(m, q, limit):
    orders = list(permutations(range(m)))
    # Canonical weak ranks use every integer from zero to their maximum.
    ballots = [v for v in product(range(m), repeat=m) if set(v) == set(range(max(v)+1))]
    costs = [[sum((v[a] > v[b]) * 2 + (v[a] == v[b])
                  for a, b in combinations(order, 2)) for order in orders] for v in ballots]
    cap = q ** (m * (m - 1))
    laws = {}
    edges = 0
    for n in range(limit + 1):
        for idx in combinations_with_replacement(range(len(ballots)), n):
            model = Model(m, [ballots[i] for i in idx], q, weak=True)
            weights = [q ** -sum(costs[i][j] for i in idx) for j in range(len(orders))]
            z = sum(weights)
            law = tuple(model.probability(o) for o in orders)
            if law != tuple(w/z for w in weights):
                raise AssertionError(("exact distribution", idx))
            laws[idx] = law
            for removed in set(idx):
                k = idx.index(removed)
                prev = laws[idx[:k]+idx[k+1:]]
                edges += 1
                if any(x > cap*y or y > cap*x for x, y in zip(law, prev)):
                    raise AssertionError(("privacy", idx, removed))
    return dict(items=m, q=str(q), through=limit, ballot_types=len(ballots),
                profiles=len(laws), additions=edges, ratio_cap=str(cap),
                directional_inequalities=2*edges*len(orders))


if __name__ == "__main__":
    print(json.dumps([check(3, F(169, 144), 3), check(4, F(13, 12), 2)],
                     indent=2, sort_keys=True))

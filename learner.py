"""Exact Kemeny sampling with fixed public candidates and rational base.

Only release() is a private output. All diagnostics are sensitive.
"""
from fractions import Fraction
from itertools import permutations
from math import log1p
from secrets import randbelow


def _items(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _integer(x):
    if type(x) is not int:
        raise ValueError("expected a Python integer")
    return x


def _order(values, m):
    order = tuple(_integer(i) for i in values)
    if sorted(order) != list(range(m)):
        raise ValueError("expected a permutation of 0,...,m-1")
    return order


def _ranks(order, m):
    rank = [0] * m
    for i, x in enumerate(_order(order, m)):
        rank[x] = i
    return rank


def _distance(first, second):
    ranks = _ranks(second, len(first))
    return sum(ranks[x] > ranks[y] for i, x in enumerate(first) for y in first[i+1:])


class Model:
    """Strict ballots are permutations from best to worst.

    With weak=True, supply an integer rank per item (lower is better).
    Ties cost half a disagreement. Weak mode doubles costs and epsilon.
    """

    def __init__(self, m, ballots, q, *, weak=False):
        if _integer(m) < 1:
            raise ValueError("the public item count must be positive")
        if type(q) not in (int, Fraction) or q < 1:
            raise ValueError("use an integer or Fraction base >= 1")
        self.m = m
        self.q = Fraction(q)
        self.scale = 2 if weak else 1
        self.n = 0
        self.full = (1 << m) - 1
        u = [[0] * m for _ in range(m)]
        for row in ballots:
            rank = tuple(_integer(i) for i in row) if weak else _ranks(row, m)
            if len(rank) != m:
                raise ValueError("wrong rank vector length")
            for i in range(m):
                for j in range(i):
                    loss = (1 if rank[i] == rank[j] else
                            self.scale * int(rank[i] > rank[j]))
                    u[i][j] += loss
                    u[j][i] += self.scale - loss
            self.n += 1
        self._loss = u
        a, b = self.q.as_integer_ratio()
        self._factor = [
            [a ** (self.n * self.scale - x) * b ** x for x in row] for row in u
        ]
        self._z = [1]
        for mask in range(1, self.full + 1):
            self._z.append(sum(self._weight(mask, i) for i in _items(mask)))

    @property
    def epsilon(self):
        """Informational float. Calibration uses q exactly."""
        return self.scale * (self.m * (self.m - 1) // 2) * log1p(self.q - 1)

    def _weight(self, mask, item):
        rest = mask ^ (1 << item)
        w = self._z[rest]
        for j in _items(rest):
            w *= self._factor[item][j]
        return w

    def top_probabilities(self):
        """Exact marginals for public benchmarks only."""
        return tuple(Fraction(self._weight(self.full, i), self._z[self.full])
                     for i in range(self.m))

    def probability(self, order):
        order = _order(order, self.m)
        w = 1
        for pos, i in enumerate(order):
            for j in order[pos+1:]:
                w *= self._factor[i][j]
        return Fraction(w, self._z[self.full])

    def _unrank(self, ticket):
        """Map a uniform integer to a ranking without floating point."""
        if not 0 <= _integer(ticket) < self._z[self.full]:
            raise ValueError("ticket out of range")
        mask, order = self.full, []
        while mask:
            for i in _items(mask):
                w = self._weight(mask, i)
                if ticket < w:
                    order.append(i)
                    mask ^= 1 << i
                    # This block contains whole copies of the suffix partition.
                    ticket %= self._z[mask]
                    break
                ticket -= w
        return tuple(order)

    def release(self):
        """One draw. Keep the ticket, partition and model private."""
        return self._unrank(randbelow(self._z[self.full]))

    def cost(self, order):
        """Integer cost (doubled in weak mode). Sensitive."""
        order = _order(order, self.m)
        return sum(self._loss[x][y] for i, x in enumerate(order) for y in order[i+1:])

    def certificate(self):
        """Strict-ballot radius and lower bound on total optimal mass.

        Small public examples only. This diagnostic enumerates m! orders.
        """
        if self.scale != 1 or self.m < 2:
            raise ValueError("certificate requires strict ballots and m >= 2")
        scores = {s: self.cost(s) for s in permutations(range(self.m))}
        best = min(scores.values())
        opt = [s for s in scores if scores[s] == best]
        h = len(opt)
        if h > 1:
            return 0, h / (h + (len(scores) - h) / self.q)
        winner = opt[0]
        gaps = [(cost - best, _distance(winner, s))
                for s, cost in scores.items() if s != winner]
        radius = min((g + d - 1) // d for g, d in gaps)
        relative = Fraction(1)
        for _, d in gaps:
            lower = (radius - 1) * d + 1
            lower += (self.n * d - lower) % 2
            relative += self.q ** (-lower)
        return radius, 1 / relative


def release(m, ballots, q, *, weak=False):
    """One ranking. Fix public m, q and mode. Use one row per contributor."""
    return Model(m, ballots, q, weak=weak).release()

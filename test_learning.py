"""Unit tests. Run the larger graph and privacy audits separately."""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from math import factorial, log
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

import benchmark
import certificate
import cues
from learner import Model, release
import tray


ABC, BCA, CAB = (0, 1, 2), (1, 2, 0), (2, 0, 1)
EXAMPLE = [ABC]*3 + [BCA, CAB]


class LearnerTests(unittest.TestCase):
    def test_upstream_five_votes(self):
        orders = list(permutations(ABC))
        model = Model(3, EXAMPLE, 2)
        self.assertEqual([model.cost(s) for s in orders], [4, 7, 7, 8, 8, 11])
        self.assertEqual(model.certificate(), (2, F(32, 45)))
        self.assertEqual([model.probability(s) for s in orders],
                         [F(w, 177) for w in (128, 16, 16, 8, 8, 1)])

    def test_cycle(self):
        model = Model(3, [ABC, BCA, CAB], 2)
        self.assertEqual(model.certificate(), (0, F(2, 3)))
        self.assertEqual(model.top_probabilities(), (F(1, 3),)*3)

    def test_every_ticket(self):
        for model in (Model(3, [ABC, CAB], F(3, 2)),
                      Model(3, [(1, 1, 0)], 2, weak=True),
                      Model(4, [], 3)):
            z = model._z[-1]
            counts = Counter(model._unrank(t) for t in range(z))
            for s in permutations(range(model.m)):
                self.assertEqual(F(counts[s], z), model.probability(s))
            for bad in (-1, z):
                with self.assertRaises(ValueError):
                    model._unrank(bad)

    def test_release_is_order_only(self):
        with patch("learner.randbelow", return_value=0) as rng:
            self.assertEqual(release(3, EXAMPLE, 2), ABC)
            rng.assert_called_once_with(Model(3, EXAMPLE, 2)._z[-1])

    def test_six_item_marginal(self):
        orders = list(permutations(range(6)))
        votes = Random(43).sample(orders, 7)
        q = F(17, 16)
        model = Model(6, votes, q)
        weights = [q**-model.cost(s) for s in orders]
        z = sum(weights)
        for i, p in enumerate(model.top_probabilities()):
            self.assertEqual(p, sum(w for w, s in zip(weights, orders) if s[0] == i)/z)

    def test_twelve_items_empty(self):
        model = Model(12, [], 2)
        self.assertEqual(model._z[-1], factorial(12))
        self.assertEqual(model.top_probabilities(), (F(1, 12),)*12)
        self.assertEqual(model._unrank(factorial(12)-1), tuple(reversed(range(12))))

    def test_weak_scaling(self):
        q = F(13, 12)
        weak = Model(3, [(0, 1, 2), (2, 0, 1), (1, 1, 1)], q, weak=True)
        strong = Model(3, [ABC, BCA], q*q)
        self.assertAlmostEqual(weak.epsilon, 6*log(13/12))
        for s in permutations(ABC):
            self.assertEqual(weak.probability(s), strong.probability(s))
        with self.assertRaises(ValueError):
            weak.certificate()

    def test_uniform_and_singleton(self):
        self.assertEqual(Model(3, EXAMPLE, 1).top_probabilities(), (F(1, 3),)*3)
        self.assertEqual(release(1, [(0,)], 2), (0,))
        self.assertEqual(Model(3, [], 2).certificate(), (0, 1))

    def test_invalid_input(self):
        for vote in ((1, 1, 2), (1, 2), (0, 1, 3), (0, True, 2)):
            with self.assertRaises(ValueError):
                Model(3, [vote], 2)
        for q in (0, .5, 1.1, F(-2)):
            with self.assertRaises(ValueError):
                Model(3, [], q)
        with self.assertRaises(ValueError):
            Model(4, [ABC], 2, weak=True)


class PublicExamples(unittest.TestCase):
    def test_rational_return(self):
        for fp in (F(1, 1000), F(1, 10000), F(7, 20000)):
            exact = [float(certificate.exact_score(s, fp)) for s in "JCH"]
            np.testing.assert_allclose(exact, tray.expected(float(fp)), rtol=0, atol=1e-14)
        self.assertLess(certificate.not_j_bound(F(1, 1000)), F(581, 10**24))

    def test_sensors(self):
        a = tray.ballot_scores(.001, 16, 500, np.random.default_rng(123))
        b = tray.ballot_scores(.001, 16, 500, np.random.default_rng(123))
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a[:, 1] == 5444*16).all())
        lo, hi = tray.strict_top_bounds(.001)
        self.assertTrue(.86236 < lo < hi < .86237)

    def test_ordinal_reversal(self):
        # Two narrow wins and one large loss.
        data = np.array([[[5, 4, 0], [5, 4, 0], [-9, 4, 0]]])
        self.assertEqual(benchmark.make_votes(data, 1, 3, "rank").argmin(), 0)
        self.assertEqual(benchmark.make_votes(data, 1, 3, "reward").argmin(), 1)

    def test_pair_ties(self):
        data = np.array([[[2, 2, 1]]])
        np.testing.assert_array_equal(benchmark.make_votes(data, 1, 1, "rank"),
                                      [[[1, 1, 4]]])

    def test_cues(self):
        rows = cues.load_rows()
        train, test = (cues.ballots(rows, split) for split in ("train", "test"))
        self.assertEqual((len(rows), len(train), len(test)), (348, 71, 16))
        self.assertEqual(sum(len(set(v)) == 1 for v in train), 47)
        self.assertEqual(sum(len(set(v)) == 1 for v in test), 14)
        self.assertTrue(all(v[1] == v[2] for v in test))
        self.assertEqual(cues.prefix_width(["", "L", "LR", "LL", "LR", "R"]), 3)
        self.assertEqual(cues.tags([(1, -1), (2, 0)], {1}), [False, True])

    def test_test_loss(self):
        train = cues.ballots(cues.load_rows())
        model = Model(4, train, F(13, 12), weak=True)
        probs = model.top_probabilities()
        self.assertAlmostEqual(float(probs[1]), .2530794508)
        self.assertEqual(sum(probs), 1)


if __name__ == "__main__":
    unittest.main()

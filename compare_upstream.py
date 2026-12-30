"""Optional integration check against rbajaj5/kemeny-dp-posets (see README)."""
from fractions import Fraction
import json
from math import log

from kemeny_dp.core import KemenyAnalyzer, RankingSpace
from kemeny_dp.mechanisms import exponential_kemeny_probabilities
from kemeny_dp.subset_dp import exact_kemeny_stability_subset_dp

from audit import histograms, ORDERS
from learner import Model


def compare():
    space = RankingSpace.create(3)
    analyzer = KemenyAnalyzer(space)
    q = Fraction(5, 4)
    # With the upstream denominator 2D, this input produces weights q^(-cost).
    nominal = 6 * log(q)
    error = 0.
    radius_checks = 0
    probabilities = 0
    for hist in histograms(8):
        votes = [s for count, s in zip(hist, ORDERS) for _ in range(count)]
        model = Model(3, votes, q)
        if votes:
            cert = exact_kemeny_stability_subset_dp(votes)
            if cert.uniqueness_radius != model.certificate()[0]:
                raise AssertionError(("radius", hist))
            radius_checks += 1
        upstream = exponential_kemeny_probabilities(analyzer, hist, nominal)
        for s, observed in zip(space.rankings, upstream, strict=True):
            error = max(error, abs(observed - float(model.probability(s))))
            probabilities += 1
    if error > 1e-14 or probabilities != 18018 or radius_checks != 3002:
        raise AssertionError((error, probabilities, radius_checks))
    return dict(reference="rbajaj5/kemeny-dp-posets@28a1b9866726456a3c55ad949a449e3a0d841278",
                input_epsilon=nominal, matched_q=str(q), radius_checks=radius_checks,
                probabilities=probabilities, max_abs_error=error)


if __name__ == "__main__":
    print(json.dumps(compare(), sort_keys=True, indent=2))

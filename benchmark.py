"""Run both public examples. Compute conditional release laws without drawing.

The seeded streams model synthetic sensors and imitation only. Model.release()
uses separate system randomness and is never seeded by this benchmark.
"""
import csv
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

import cues
from learner import Model
from population import FIELDS
from tray import expected, ballot_scores, strict_top_bounds

Q = Fraction(13, 12)
TRIALS = 2048
NAMES = "JCH"


def laws(votes, bases):
    m = len(votes[0])
    orders = list(permutations(range(m)))
    reference = Model(m, votes, 1, weak=True)
    cost = np.array([reference.cost(o) for o in orders])
    opt = cost == cost.min()
    for base in bases:
        if base is None:
            p = opt / opt.sum()
        else:
            model = Model(m, votes, base, weak=True)
            exact = [model.probability(o) for o in orders]
            if sum(exact) != 1:
                raise ArithmeticError("unbalanced partition")
            p = np.array(list(map(float, exact)))
        yield p


def save(out, name, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v
                             for k, v in row.items()})


def cue_report(out):
    data = cues.load_rows()
    train, test = (cues.ballots(data, s) for s in ("train", "test"))
    names = cues.CANDIDATES
    orders = list(permutations(range(4)))
    train_model = Model(4, train, 1, weak=True)
    test_model = Model(4, test, 1, weak=True)
    heldout = np.array([test_model.cost(s) for s in orders]) / (12 * len(test))
    losses = np.array(test)
    regret = (losses - losses.min(axis=1, keepdims=True)).mean(0)
    forms = np.array([sum(row["forms"] for row in data
                         if row["split"] == "test" and row["policy"] == name)
                      for name in names])
    rows, detail = [], []
    bases = [1, Q, Q**2, Q**4, None]
    for base, p in zip(bases, laws(train, bases)):
        top = np.bincount([s[0] for s in orders], weights=p)
        rows.append(dict(q=str(base) if base else "nonprivate",
                         epsilon=Model(4, [], base, weak=True).epsilon if base else "",
                         **dict(zip(names, top)), pair_loss=p @ heldout,
                         width_regret=top @ regret, sum_forms=top @ forms))
    for order in orders:
        detail.append(dict(order=">".join(names[i] for i in order),
                           train_cost2=train_model.cost(order),
                           test_cost2=test_model.cost(order)))
    save(out, "cue_learning.csv", rows)
    save(out, "cue_costs.csv", detail)


def cost_matrix(votes):
    """Integer doubled losses in lexicographic order for a batch of profiles."""
    terms = []
    for a, b, c in permutations(range(3)):
        terms.append(sum(1 + np.sign(votes[:, :, x] - votes[:, :, y])
                         for x, y in ((a, b), (a, c), (b, c))).sum(1))
    return np.stack(terms, axis=1)


def panel_laws(votes, bases):
    """Group equal score vectors. Every such group has one conditional law."""
    cost = cost_matrix(votes)
    unique, idx, inverse, counts = np.unique(
        cost, axis=0, return_index=True, return_inverse=True, return_counts=True)
    probabilities = []
    for row, i in zip(unique, idx):
        profile = votes[i].tolist()
        model = Model(3, profile, 1, weak=True)
        if [model.cost(s) for s in permutations(range(3))] != row.tolist():
            raise AssertionError("vectorized ballot costs disagree")
        probabilities.append(list(laws(profile, bases)))
    return np.asarray(probabilities)[inverse.reshape(-1)], unique, counts


def mean_se(samples):
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(len(samples))


def combine(position_law, population):
    """Mean and first-order SE for two independently generated sample means."""
    x = position_law @ population.mean(0)
    y = np.einsum("i,rik->rk", position_law.mean(0), population)
    return x.mean(0), np.hypot(mean_se(x)[1], mean_se(y)[1])


def make_votes(scores, n, k, mode):
    """Group k panels per contributor. Lower numbers always rank first."""
    data = scores[:, :n*k].reshape(len(scores), n, k, 3)
    if mode == "reward":
        return -data.sum(2)
    if mode == "rank":
        # Sum per-panel ranks. Ties receive midranks (times two).
        comparisons = np.sign(data[..., None, :] - data[..., :, None])
        return (2 + comparisons.sum(-1)).sum(2)
    raise ValueError(mode)


def tray_report(out):
    raw = np.loadtxt(out / "population.csv", delimiter=",", skiprows=1)
    if raw.shape != (3*256*3, 7):
        raise ValueError("run population.py first")
    pop = raw[raw[:, 0] == 4000, 3:].reshape(256, 3, 4)
    orders = np.array(list(permutations(range(3))))
    # Initially 240 independent panels. Reuse the same panels at each grouping.
    designs = [(240 // k, k, "reward") for k in (1, 2, 4, 8, 16)]
    designs += [(15, 16, "rank"), (15, 1, "reward")]
    bases = [1, Q, Q**2, Q**4, None]
    rows, checks, paired = [], [], []
    for fp, seed in ((.001, 14601), (.0001, 14602), (.00035, 14603)):
        means = expected(fp)
        oracle = means.argmax()
        scores = ballot_scores(fp, 1, TRIALS * 240, np.random.default_rng(seed))
        scores = scores.reshape(TRIALS, 240, 3)
        share = (scores[:, :, 0] > scores[:, :, 1:].max(axis=2)).mean()
        lo, hi = strict_top_bounds(fp)
        print(f"fp={fp} means={means}, J strictly top: {share:.6f}, bounds {lo:.10f}..{hi:.10f}")
        ref = {}
        for n, k, mode in designs:
            votes = make_votes(scores, n, k, mode)
            probs, unique, counts = panel_laws(votes, bases)
            design = dict(fp=fp, ballots=n, panels_per_ballot=k, mode=mode)
            for cost, times in zip(unique, counts):
                checks.append(dict(**design, frequency=times,
                                   **{"".join(NAMES[i] for i in order): c
                                      for order, c in zip(orders, cost)}))
            for j, base in enumerate(bases):
                p = probs[:, j, :]
                tag = str(base) if base else "nonprivate"
                top = p @ np.eye(3)[orders[:, 0]]
                success = top[:, oracle]
                if n == 240:
                    ref[tag] = success
                delta, error = mean_se(success - ref[tag])
                if n == 15 and k == 16 and mode == "reward":
                    ref["reward", tag] = success
                gain, gain_se = ("", "")
                if mode == "rank":
                    gain, gain_se = mean_se(ref["reward", tag] - success)
                paired.append(dict(**design, q=tag, delta_best_vs_240=delta, se=error,
                                   reward_minus_rank=gain, gain_se=gain_se))
                oracle_position = p @ (orders == oracle)
                metrics, se = combine(oracle_position, pop)
                j_metrics, j_se = combine(p @ (orders == 0), pop)
                loss = means.max() - top @ means
                row = dict(**design, q=tag,
                           epsilon=Model(3, [], base, weak=True).epsilon if base else "",
                           oracle=NAMES[oracle], **dict(zip(NAMES, top.mean(0))),
                           p_best=success.mean(), se_best=mean_se(success)[1],
                           regret=loss.mean(), se_regret=mean_se(loss)[1])
                for label, est, err in (("best", metrics, se), ("J", j_metrics, j_se)):
                    for name, val, sd in zip(FIELDS, est, err):
                        row[label + "_" + name] = val
                        row[label + "_" + name + "_se"] = sd
                rows.append(row)
    save(out, "tray_learning.csv", rows)
    save(out, "tray_histograms.csv", checks)
    save(out, "paired.csv", paired)


if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    cue_report(dest)
    tray_report(dest)

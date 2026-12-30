"""Post-processing of a single private order. Positions 0, 1, 2 denote ranks.

The imitation process never sees training votes, scores, q, or sample sizes.
"""
import numpy as np


def simulate(runs=256, seed=48127, scores=(.02, 0., -.02)):
    """Per-run estimates by rank, at three checkpoints, with public inputs."""
    rng = np.random.default_rng(seed)
    # Each run begins with exactly 80 agents in each position.
    start = np.tile(np.repeat(np.arange(3), 80), (runs, 1))
    state = rng.permuted(start, axis=1)
    beta = 4.
    score = np.array(scores)
    accept = 1 / (1 + np.exp(-beta * (score[None, :] - score[:, None])))
    row = np.arange(runs)[:, None]
    agent = np.arange(240)
    offset = agent % 16
    team = agent - offset
    checkpoints = (250, 1000, 4000)
    output = {}
    for t in range(1, max(checkpoints) + 1):
        # Uniform teammate excluding self, or an agent from another team.
        x = rng.integers(15, size=state.shape)
        local = team + x + (x >= offset)
        y = rng.integers(224, size=state.shape)
        far = y + 16 * (y >= team)
        peer = state[row, np.where(rng.random(state.shape) < .9, local, far)]
        copy = rng.random(state.shape) < accept[state, peer]
        state = np.where(copy, peer, state)
        explore = rng.random(state.shape) < .002
        state[explore] = rng.integers(3, size=explore.sum())
        if t + 99 in checkpoints:
            persistent = np.ones((runs, 240, 3), bool)
            teams = np.ones((runs, 15, 3), bool)
            dominant = np.ones((runs, 3), bool)
            share = np.zeros((runs, 3))
        if any(t <= end < t + 100 for end in checkpoints):
            holds = state[:, :, None] == np.arange(3)
            persistent &= holds
            teams &= holds.reshape(runs, 15, 16, 3).sum(2) >= 13
            counts = holds.sum(1)
            dominant &= counts >= 216
            share += counts / 24000
        if t in checkpoints:
            output[t] = np.stack((persistent.mean(1), teams.mean(1),
                                  dominant.astype(float), share), axis=2)
    return output


FIELDS = ("micro", "meso", "macro", "share")


if __name__ == "__main__":
    import csv
    import sys
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("horizon", "run", "position", *FIELDS))
    for t, data in simulate().items():
        for run, values in enumerate(data):
            for i, row in enumerate(values):
                writer.writerow((t, run, i, *(f"{v:.10f}" for v in row)))

# Private Kemeny learning

A differentially private learner can recover a consensus almost perfectly and still pick the policy with the lower average reward. How much does it matter **when a voter turns experience into a ranking**?

In the baseline tray simulation, 15 synthetic voters each saw 16 panels. Ranking by total reward put the best policy first **97.80%** of the time. Averaging the same panels' ranks put it first **1.01%** of the time. Both used one private ranking at $\varepsilon=12\log(13/12)\approx0.961$. With a more accurate sensor the ordering reversed.

![Probability of putting the highest-return policy first at three sensor error rates](results/comparison.svg)

[Experiment design and results](EXPERIMENTS.md) · [Privacy and learning proofs](THEORY.md) · [Reproduction](#reproduce-the-results)

## What the code does

The learner extends the add/remove ballot model from [Bajaj and Burns, Kemeny DP Posets](https://github.com/rbajaj5/kemeny-dp-posets/tree/28a1b9866726456a3c55ad949a449e3a0d841278). It samples a full ranking with exact integer weights via dynamic programming over subsets. Ties are allowed in the input. The core has no third-party dependencies.

```python
from fractions import Fraction
from learner import release

# One ballot per contributor. Positions in a tuple correspond to items.
# Smaller ranks win. The last voter ties items 0 and 1.
votes = [(0, 1, 2), (1, 2, 0), (0, 0, 1)]
order = release(3, votes, Fraction(169, 144), weak=True)
print(order)  # one randomized permutation from best to worst
```

**Privacy boundary.** Fix the candidates, base, input mode and record conversion in advance. A single ranking has pure add/remove privacy cost $\binom m2\log q$ for strict input permutations and twice that for weak rank vectors. Only the sampled order or its post-processing is the intended release. The probabilities, certificates, ballots and benchmark files are sensitive diagnostics on real data. All published examples use public or synthetic inputs. No production hardening or automatic privacy accounting is supplied.

## Evidence

- **Robots.** When a single panel defines each of 240 independent ballots at baseline, the probability of putting anything other than local sensing first is below $5.81\times10^{-22}$ under the model. Hybrid sensing has higher expected return. [Derivation](EXPERIMENTS.md#why-one-panel-voters-almost-certainly-favor-j) and [rational checker](certificate.py).
- **Population dynamics.** In the baseline 15-voter total-reward experiment, hybrid sensing averaged 94.91% adoption over the final 100 rounds, while only 40.67% of robots held it throughout. [Microscopic, team and population measures](EXPERIMENTS.md#what-spreads-through-teams).
- **Japanese cue selection.** A separate four-policy test on [public text measurements](cues.csv) preserved tied votes. The six-cue and full 15-cue policies tied on all 16 held-out documents. Only two documents distinguished any alternatives. [Limitations and results](EXPERIMENTS.md#separate-example-with-japanese-mathematical-prose).

## Reproduce the results

Tested on Python 3.12.16 with NumPy 2.3.5. From the repository root on a POSIX shell, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
sh verify.sh
```

The script runs 15 tests, replays the simulations and exact checks in a temporary directory and byte-compares their results. The seed controls only public simulations. Numerical libraries and platforms can change the last reported digits. For a standard-library-only audit use `python3 audit.py`, `python3 weak_audit.py` and `python3 certificate.py`.

| Check | Profiles | Add/remove edges | Directional inequalities |
|---|---:|---:|---:|
| [Three items, strict through 8 ballots](results/audit.json) | 3,003 | 10,296 | 123,552 |
| [Three items, weak through 3 ballots](results/weak_audit.json) | 560 | 1,365 | 16,380 |
| [Four items, weak through 2 ballots](results/weak_audit.json) | 2,926 | 5,700 | 273,600 |

The strict audit also compares the radius formula with breadth-first search from tied profiles. Finite checks test the implementation. [The proof](THEORY.md#privacy-proof) handles arbitrary valid profiles.

### Optional upstream checks

The [integration check](results/upstream.json) matched all 3,002 nonempty stability radii and 18,018 probability values within $1.12\times10^{-16}$ at matched weights. To rerun it and rebuild the public cue measurements, use fresh checkout paths.

```sh
git clone https://github.com/rbajaj5/kemeny-dp-posets.git ../posets
git -C ../posets checkout --detach 28a1b9866726456a3c55ad949a449e3a0d841278
PYTHONPATH=../posets/src python3 compare_upstream.py
git clone https://github.com/rbajaj5/kmnist-japanese-math.git ../kmnist
git -C ../kmnist checkout --detach 77fc7c73e8a5a569d01aea01e100105b7bcebc7b
python3 cues.py ../kmnist --out replay.csv
cmp cues.csv replay.csv
```

The [tray inputs](tray.py) reproduce 16 public clock pairs from [Neural Hanzi](https://github.com/rbajaj5/neural-hanzi/tree/c0c4c4452825d9ff2937e972faf259677f62ae9f/examples/aei_population). All three source repositories remain independent. OpenAI Codex assisted with implementation, simulations and exposition. The results are research examples pending independent review.

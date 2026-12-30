# When does a private ranking pick the higher-return policy?

## Tray handoff

The [Neural Hanzi population experiment](https://github.com/rbajaj5/neural-hanzi/tree/c0c4c4452825d9ff2937e972faf259677f62ae9f/examples/aei_population) supplies clocks, policy definitions, payoffs and imitation rules. This study adds a private learning step. Training voters and downstream simulated robots are different populations. No hardware trial or human data collection took place.

Each panel uses the same 16 public simulated handoff clocks. For the four seeds the timely support times are 1.34, 1.36, 1.34 and 1.38 seconds and the corresponding receipt times are 1.42, 1.46, 1.40 and 1.44. Each pair also supplies a late grasp (+2.60 s to both), a late receipt (+2 s to receipt) and a failed grasp (neither event).

- **J** uses the first positive local sensor check, every 0.2 s starting at 1.4 s.
- **C** waits for confirmation from the receiver.
- **H** accepts confirmation or two consecutive positive readings starting at 1.8 s, whichever comes first.

Checks end at 6 s. An unresolved hold costs 7.5 s. Each attempt earns completion minus five times premature release minus 0.1 times seconds held. The sensor fires with probability 0.95 after support and $f$ before support, independently across checks, policies and repeated panels. Exact integration of this model gives the following expected returns per attempt.

| False alarm per unsupported check | J | C | H | Best |
|---:|---:|---:|---:|:---|
| 0.100% | 0.345386 | 0.340250 | 0.375158 | H |
| 0.035% | 0.375398 | 0.340250 | 0.375192 | J |
| 0.010% | 0.387039 | 0.340250 | 0.375196 | J |

[Exact fractions](results/certificate.json) come from a backward recurrence in [certificate.py](certificate.py). The simulator independently builds first-release distributions by forward propagation in [tray.py](tray.py).

### Matched comparison

For each of 2,048 trials per setting, generate 240 panels. Give the same 15 voters the same 16 panels apiece under two conversion rules. Each contributes exactly one weak ballot.

- **Reward** ranks policies by total reward across those 16 panels.
- **Rank** ranks policies by average panel rank, giving ties midranks. This discards the size of each win or loss.

Use weak mode with $q=169/144$, so $\varepsilon=12\log(13/12)\approx0.960512$. Each cell averages the conditional probability that the best expected-return policy ranks first. The sampler's full distribution is integrated exactly per profile, converted to floating point and averaged across training trials. The last column gives the paired difference in percentage points with one Monte Carlo standard error.

| False alarm | Reward | Rank | Reward minus rank |
|---:|---:|---:|---:|
| 0.100% | 97.80% | 1.01% | +96.79 ± 0.05 |
| 0.035% | 39.07% | 99.18% | −60.11 ± 0.51 |
| 0.010% | 91.22% | 99.18% | −7.96 ± 0.20 |

At baseline, occasional costly mistakes make J attractive on most individual panels despite its smaller expected return. Without privacy noise the two aggregation rules put H first in 100% and 0% of these trials, respectively, using uniform choice among optimal orders. At 0.035%, the expected-return gap between J and H is just 0.000206. A large difference in selection rates there has little impact on mean reward. See the `regret` column for the expected loss from using the first policy.

[Full grid](results/tray_learning.csv) · [Paired comparisons](results/paired.csv) · [Doubled cost histograms](results/tray_histograms.csv)

The grid also varies the number of panels per ballot through 1, 2, 4, 8 and 16 at fixed total volume. Those comparisons **change the unit of privacy**. A 15-voter, one-panel control uses only the first 15 panels. The matched table above holds the unit fixed. The other bases give uniform, half-budget, double-budget and nonprivate controls. The rows reuse sensors within a setting. Do not pool them as independent experiments. Very small probabilities appear in scientific notation. Rare-event means and standard errors can be unreliable, which motivates the following direct bound.

### Why one-panel voters almost certainly favor J

This calculation uses **240 independent one-panel voters**, different from the 15-voter comparison above. J faces 13 unsupported checks on each late grasp and 24 on each failed grasp, or 148 in total. One premature release already puts the panel below C's fixed total of 5.444. Even ignoring all time costs except unresolved failures, the most generous one-failure total is $12-5-3(0.75)=4.75$.

With no early release and at most ten supported misses before the twelfth successful reading, J meets all deadlines. The latest first supported check is 4.0 s, leaving room for ten misses. Its twelve successful holds total at most $8(1.4)+4(4.0)+10(0.2)=29.2$ seconds. H needs at least $5.72+4(4.0)+4(2.0)=29.72$ seconds for those same successes, and C is slower. A premature release only reduces the corresponding attainable reward. Independent sensor draws therefore give

$$
p_0=(1-f)^{148}\sum_{j=0}^{10}\binom{11+j}{j}(0.95)^{12}(0.05)^j
\le p=\Pr(J\text{ strictly first})\le(1-f)^{148}.
$$

At baseline this puts $p$ between 0.8623672530 and 0.8623672549. Suppose $B$ of $n$ ballots put J strictly first. Move J up $d$ positions to the top of any output while preserving the order of C and H. The original doubled cost exceeds the moved order's by at least $2d(2B-n)$, since each supporter contributes $+2$ per crossed pair and every other voter contributes at worst $-2$. For fixed $d=1,2$ the map is injective, so the original probability mass is at most $q^{-2d(2B-n)}$.

Average over $B\sim\mathrm{Binomial}(n,p)$ and use monotonicity in $p$ to obtain

$$
\Pr(\text{J not first})\le
\sum_{d=1}^{2}\left[(1-p_0)q^{2d}+p_0 q^{-2d}\right]^n
< 5.81\times10^{-22}
$$

for $f=0.001$, $n=240$, $q=169/144$. The last inequality is checked with rational arithmetic. This is an upper bound under the specified sensor law. It illustrates how reliably optimizing the ranking objective can select a lower-return policy.

### What spreads through teams?

After one release, assign the reported positions fixed public imitation scores $+0.02,0,-0.02$. This is a modeling choice. The previous experiment used cardinal feedback. Here the raw training data and true returns never enter imitation.

A population starts with 80 robots per position shuffled across 15 teams of 16. Each round a robot chooses a different teammate with probability 0.9 or a uniformly chosen outsider otherwise. It copies with probability $1/(1+\exp(-4\Delta))$, where $\Delta$ is the peer's score minus its own. All update simultaneously. Afterward each independently redraws uniformly with probability 0.002.

The dynamics are symmetric under relabeling of policies, so [256 independent runs by rank](results/population.csv) suffice. For each learned scenario we weight each rank's outcomes by the probability that the policy occupies that rank. All scenarios share those runs. The `*_se` columns combine independent training and population mean errors by the first-order delta method. They exclude uncertainty about the clocks or sensor model. Zero observed variance need not imply impossibility.

| Baseline H, 15 voters × 16 panels | Robot persistence | Team persistence | Population dominance | Mean share |
|---|---:|---:|---:|---:|
| Reward | 40.67% | 53.13% | 63.80% | 94.91% |
| Rank | 0.42% | 0.55% | 0.66% | 3.06% |

The window is rounds 3,901–4,000. A robot must retain H throughout, a team must keep at least 13 of 16 on H throughout, and a population must keep at least 216 of 240 on H throughout. Mean share has no threshold. The raw file also covers the 100 rounds ending at 250 and 1,000. Exploration rules out permanent fixation almost surely. These are finite-window results.

## Separate example with Japanese mathematical prose

The [public six-cue study](https://github.com/rbajaj5/kmnist-japanese-math/tree/77fc7c73e8a5a569d01aea01e100105b7bcebc7b) defines four candidates here. Plain keeps the vocabulary unsplit. Six uses the minimal set れる, 話題, これ, 曲面, 対し, 全体. Band15 uses the full successful draw and triad15 uses the original three cue families. All tagged variants use one binary flag for a cue within eight tokens in the same tree, excluding the center.

Each public source gets one weak ballot. For each form, count prefix-maximal distinct demand strings. Take the maximum across forms for each attachment order and sum the two widths. Lower wins. This is a per-source lower-bound proxy. It cannot recover the pooled exact grammar optimum from rankings. See [cues.py](cues.py) for reconstruction and [cues.csv](cues.csv) for the 348 public measurements.

Of the 71 training sources, 47 tie all four alternatives. The two optimum orders begin with band15 and triad15 in either order, followed by six and plain. At $q=13/12$, the same $\varepsilon$ as the tray comparison, the probability of first place is 38.38% for band15, 36.14% for triad15, 25.31% for six and 0.17% for plain.

Only two of the 16 supplementary sources distinguish any policies. In the order plain, six, band15, triad15 their widths are (8, 7, 7, 8) and (27, 21, 21, 27). Six and band15 tie on every held-out document. Summed within-source vocabulary sizes are 5,351 and 5,407 respectively. That descriptive count was excluded from the ballot.

[Expected test loss](results/cue_learning.csv) is Kendall loss divided by six per document, with half loss on ties. It is 0.48269 for this private law, 0.50000 for uniform orders and 0.48958 for uniform optimal training orders. The sample offers little evidence for generalization. The width regret column uses the first policy's excess over the best width per document. [All 24 order costs](results/cue_costs.csv) use doubled units.

The candidate dictionary was discovered using the 71 public training sources. The supplements differ in genre and extraction quality. There is no privacy claim for discovery, author-level records, publication of these diagnostics, or selecting a method after inspecting these results. The two examples share only the learner.

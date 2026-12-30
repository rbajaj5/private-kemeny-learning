# Learning a ranking with one private release

## Model and threat boundary

Fix a public set of $m$ items and $D=\binom m2$. Each contributor supplies one ballot. A strict ballot is an ordering. A weak ballot ranks every item and allows equal ranks. Let $\ell_v(s)$ be the number of pairwise disagreements between output order $s$ and ballot $v$, charging $1/2$ for each tied input pair. Hence $0\le\ell_v(s)\le D$. On strict ballots this is Kendall distance.

Let $h=1$ in strict mode and $h=2$ in weak mode, and define $C_P(s)=h\sum_{v\in P}\ell_v(s)$. Choose a public rational $q=a/b\ge 1$. The learner samples one complete order with probability

$$
p_P(s)=\frac{q^{-C_P(s)}}{\sum_t q^{-C_P(t)}}.
$$

The output alphabet, mode, base and each contributor's local ballot conversion must be fixed independently of protected records. Removing one contributor must leave all other ballots unchanged. A shared, data-dependent codebook can violate that assumption. Adjacency is **adding or removing one ballot**. The curator sees the input. Only the sampled ranking, or a function of it and public inputs, is exposed.

## Privacy proof

Adding ballot $v$ multiplies each unnormalized weight by $f_s=q^{-h\ell_v(s)}\in[q^{-hD},1]$. Therefore

$$
q^{-hD}\le \frac{p_{P+v}(s)}{p_P(s)}
=\frac{f_s}{\sum_t p_P(t) f_t}\le q^{hD}.
$$

Summing over events proves pure $\varepsilon=hD\log q$ differential privacy in both directions, including the empty profile. This bound is tight as a supremum for $q>1$, $m\ge2$. Repeating one strict ballot makes the law concentrate on that order. Adding one more such ballot drives the reverse order's new-to-old probability ratio toward $q^{-hD}$. A replacement costs at most $2\varepsilon$ by deletion then insertion. Multiple releases on the same data compose. With $q=1$ the law is uniform.

[Upstream's exponential mechanism](https://github.com/rbajaj5/kemeny-dp-posets/blob/28a1b9866726456a3c55ad949a449e3a0d841278/src/kemeny_dp/mechanisms.py) uses the generic strict-ballot coefficient $\varepsilon/(2D)$. The one-sided change in every cost permits $\varepsilon/D$ here. To compare **identical distributions** at strict base $5/4$, the integration test passes $6\log(5/4)$ to upstream for $m=3$. The tighter privacy bound on that distribution is $3\log(5/4)$. This comparison does not imply an empirical improvement at equal actual privacy loss.

## Integer sampler

Let $u_{ij}$ be the integer cost of placing $i$ before $j$ over all $n$ records, including the factor $h$. Write $A_{ij}=a^{hn-u_{ij}} b^{u_{ij}}$. Multiplying these factors over ordered pairs in an output gives $a^{hnD}q^{-C_P(s)}$. The common factor vanishes on normalization.

For a subset $S$ of remaining items, split orders according to the first item.

$$
Z(\emptyset)=1,\qquad
W(S,i)=Z(S\setminus\{i\})\prod_{j\in S\setminus\{i\}} A_{ij},
\qquad Z(S)=\sum_{i\in S}W(S,i).
$$

Induction on $|S|$ shows that $Z$ sums exactly the integer weights. Draw one uniform ticket from $0$ to $Z(S)-1$ with `secrets.randbelow`. Locate its first-item block by integer subtraction. Its offset is uniform within that block. The block length is a multiple of the suffix partition, so reducing the offset modulo that partition gives a uniform suffix ticket. Iterate to obtain the stated law without floating-point probabilities.

The computation uses $O(nm^2 + m^2 2^m)$ arithmetic operations plus integer power construction and $O(m^2+2^m)$ stored integers. Integer sizes matter. The full partition has at most $1+\log_2(m!)+hnD\log_2 a$ bits up to rounding. The optional radius check separately enumerates $m!$ orders. This implementation assumes a trusted random source, valid inputs and sufficient resources. Timing, memory, exceptions, logs and repeated-query accounting are outside the output-only proof. This is research software.

## From stability radius to probability of an optimal release

For strict ballots and a unique winner $s$, set $g_t=C_P(t)-C_P(s)$ and $d_t=d_K(s,t)$. The [Bajaj–Burns radius](https://github.com/rbajaj5/kemeny-dp-posets/blob/28a1b9866726456a3c55ad949a449e3a0d841278/notes/RESULTS.md) is

$$
R=\min_{t\ne s}\left\lceil g_t/d_t\right\rceil .
$$

An edit changes the gap by at most $d_t$. Adding copies of $t$ achieves this decrease, so the formula gives distance to loss of uniqueness. The first loss need not be a tie with this particular rival. In a three-item profile the independent graph audit checks distance to a tied optimum directly over its finite range.

Each of the $n d_t$ individual comparisons on differing pairs contributes $+1$ or $-1$ to the gap. Thus $g_t\equiv n d_t\pmod 2$. Define $L_d$ to be the least integer at least $(R-1)d+1$ of parity $nd$. The ceiling formula implies $g_t\ge L_{d_t}$, hence

$$
p_P(s)\ge\left(1+\sum_{t\ne s} q^{-L_{d_t}}\right)^{-1}.
$$

This lower bound uses the radius and parity, without inserting actual gaps into the right side. When $k>1$ orders tie for optimum, use radius zero and total optimal mass at least $k/(k+(m!-k)/q)$ since every other gap is at least one. These diagnostics depend on the data. Neither the radius nor the bound is a private output. The parity argument is restricted to strict rankings.

## What does the learner learn?

For independent, identically distributed ballots, $m\ge 2$, $n>0$, let $L(s)=\mathbb E[\ell_v(s)/D]$. With probability at least $1-\alpha$ over the sample and the release, for $0<\alpha<1$ and $\varepsilon>0$,

$$
L(\hat s)-\min_s L(s)
\le 2\sqrt{\frac{\log(4m!/\alpha)}{2n}}
+\frac{\log(2m!/\alpha)}{n\varepsilon}.
$$

Indeed, two-sided Hoeffding and a union bound over $m!$ orders control all empirical risks by the square-root term before doubling, with failure probability at most $\alpha/2$. A normalized empirical excess above $t$ has conditional probability at most $m!\exp(-n\varepsilon t)$ by using an optimal term in the normalizer. Substitute the second term for $t$ and combine. The bound can be vacuous at small $n$. Here $\alpha$ is a learning failure probability, separate from privacy.

This guarantees performance for **pairwise ranking loss**. The best average reward can have a different optimizer. The [tray calculation](EXPERIMENTS.md) gives a concrete case. The public Japanese documents do not justify an IID population claim.

## Background

- Ravi Andrew Bajaj and Alexander Burns, [Kemeny DP Posets](https://github.com/rbajaj5/kemeny-dp-posets/tree/28a1b9866726456a3c55ad949a449e3a0d841278). Add/remove graph, exact stability and simulation baseline.
- Frank McSherry and Kunal Talwar, [Mechanism Design via Differential Privacy](https://www.microsoft.com/en-us/research/publication/mechanism-design-via-differential-privacy/) (2007). Exponential mechanism.
- Daniel Alabi, Badih Ghazi, Ravi Kumar and Pasin Manurangsi, [Private Rank Aggregation in Central and Local Models](https://arxiv.org/abs/2112.14652) (2022). Context on private Kemeny estimation.

No claim of priority or optimal sample complexity is made.

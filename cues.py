"""Source-level cue-policy benchmark from public, frozen numeric parse trees.

Rebuild from the repository root (Python 3.10+, no third-party packages):

    git clone https://github.com/rbajaj5/kmnist-japanese-math.git ../kmnist
    git -C ../kmnist checkout --detach 77fc7c73e8a5a569d01aea01e100105b7bcebc7b
    python cues.py ../kmnist --out replay.csv
    cmp cues.csv replay.csv

See upstream SUBSETS.md, TRIAD.md and WIDER.md for masks and source provenance.
The 71 primary documents were used in the public discovery of the six cues.
Their ballots are retrospective. The 16 supplements were excluded from that
search and differ in genre, authorship and extraction quality. Each source
gets one vote regardless of length. No author-level independence is assumed.

Widths count incomparable demand strings, a lower bound for grammar size
per form. This is not an exact K solver. The sum of the two widths weights
attachment orders equally. Extra vocabulary is recorded separately and
never used to break ties. All inputs and all per-source rows here are public.
"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

# Identifiers are specific to the upstream numeric vocabulary. The 15-word
# lists come from subsets.CUES (band-3880) and triad.GROUPS respectively.
SIX = frozenset({208, 1366, 172, 1439, 20, 449})
POLICIES = {
    "plain": frozenset(),
    "six": SIX,
    "band15": SIX | {2332, 1460, 877, 363, 3099, 5665, 1638, 221, 216},
    "triad15": frozenset({206, 1747, 725, 687, 1404, 468, 5239, 3941,
                          1006, 350, 249, 105, 379, 143, 115}),
}
CANDIDATES = tuple(POLICIES)
DEFAULT = Path(__file__).with_suffix(".csv")
HASHES = {
    "corpus.json": "b5f443383fce841bb708571b8a482857dc4de56a6efb7254a5dad40e7963538a",
    "trees.json": "e8d5cd6b1d07d7d3fb6a0348fc6284e7383e3ae4eb9c4a325ffc36ebfadbc31b",
    "corpus_trees.json.gz": "feadbee6faef5453e8b7466045151b7a784798002249da0d7de6fca19e5114d6",
}
COUNTS = ("tokens", "tagged", "forms", "lr", "rl")
FIELDS = ("source", "group", "split", "policy") + COUNTS


def read_input(folder, name):
    data = (Path(folder) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"unexpected snapshot for {name}")
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def prefix_width(paths):
    """In sorted distinct strings, a nonmaximal path prefixes its successor."""
    ordered = sorted(set(paths))
    return len(ordered) - sum(b.startswith(a) for a, b in zip(ordered, ordered[1:]))


def demands(tree):
    """Count left and right children of each head; '$' marks root termination."""
    left = [0] * len(tree)
    right = [0] * len(tree)
    for i, (_, head) in enumerate(tree):
        if head != -1:
            counts = left if i < head else right
            counts[head] += 1
    for i, (word, head) in enumerate(tree):
        end = "$" if head == -1 else ""
        a, b = "L" * left[i], "R" * right[i]
        yield word, a + b + end, b + a + end


def tags(tree, cues):
    """Binary ±8-token window, reset at tree boundaries and exclude center."""
    nearby = [False] * len(tree)
    for center, (word, _) in enumerate(tree):
        if word in cues:
            for i in range(max(0, center - 8), min(len(tree), center + 9)):
                if center != i:
                    nearby[i] = True
    return nearby


def measure(trees, cues):
    by_form = defaultdict(lambda: (set(), set()))
    tokens = tagged = 0
    for tree in trees:
        flags = tags(tree, cues)
        tokens += len(tree)
        tagged += sum(flags)
        for flag, (word, lr, rl) in zip(flags, demands(tree)):
            a, b = by_form[word, flag]
            a.add(lr)
            b.add(rl)
    widths = [max(prefix_width(pair[j]) for pair in by_form.values()) for j in (0, 1)]
    return dict(tokens=tokens, tagged=tagged, forms=len(by_form), lr=widths[0], rl=widths[1])


def build_rows(folder):
    docs = read_input(folder, "corpus.json")
    pages = read_input(folder, "trees.json") + read_input(folder, "corpus_trees.json.gz")
    if (len(docs), len(pages), docs[71]["start"]) != (87, 865, 464):
        raise ValueError("unexpected source boundaries")
    for doc in docs:
        start = doc["start"] - 1
        trees = [t for p in pages[start:start + doc["units"]] for t in p["trees"]]
        split = "train" if start < 463 else "test"
        for policy, cues in POLICIES.items():
            yield dict(source=doc["id"], group=doc["group"], split=split,
                       policy=policy, **measure(trees, cues))


def load_rows(path=DEFAULT):
    """Read the public CSV once, preserving source order and string IDs."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in COUNTS:
            row[field] = int(row[field])
    return rows


def ballots(rows, split="train"):
    """Return one tuple of losses per document in CANDIDATES order. Lower wins."""
    if split not in ("train", "test"):
        raise ValueError("expected train or test")
    votes = defaultdict(dict)
    for row in rows:
        if row["split"] == split:
            vote = votes[row["source"]]
            key = row["policy"]
            if key not in POLICIES or key in vote:
                raise ValueError("unknown or duplicate policy")
            vote[key] = row["lr"] + row["rl"]
    if any(len(v) != len(CANDIDATES) for v in votes.values()):
        raise ValueError("incomplete source ballot")
    return [tuple(v[key] for key in CANDIDATES) for v in votes.values()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild public cue measurements.")
    parser.add_argument("upstream", type=Path, help="pinned kmnist-japanese-math checkout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = list(build_rows(args.upstream))
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for label in ("train", "test"):
        votes = ballots(records, label)
        print(label, len(votes), "sources,", sum(len(set(v)) == 1 for v in votes), "all tied")

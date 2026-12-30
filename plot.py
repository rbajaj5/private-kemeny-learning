"""Generate a data-driven SVG, no plotting dependencies."""
import csv
from pathlib import Path
import sys


def plot(folder):
    with (folder / "tray_learning.csv").open(encoding="utf-8") as f:
        rows = {(float(r["fp"]), r["mode"]): r for r in csv.DictReader(f)
                if r["ballots"] == "15" and r["panels_per_ballot"] == "16"
                and r["q"] == "169/144"}
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="412" viewBox="0 0 900 412">',
           '<title>How often does the private ranking put the highest-return policy first?</title>',
           '<rect width="900" height="412" fill="#fafbfc" rx="12"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#152d3b">']

    def text(x, y, label, size=15, bold=False, color="#152d3b", anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{label}</text>')

    text(28, 39, "Probability the private ranking puts the best policy first", 23, True)
    text(28, 68, "15 synthetic voters  ·  16 panels each  ·  ε ≈ 0.961  ·  2,048 paired trials", 16)
    colors = ("#036b73", "#9d4720")
    for x, label, color in zip((28, 248), ("Rank total reward", "Average panel ranks"), colors):
        fig.append(f'<rect x="{x}" y="91" width="14" height="14" rx="2" fill="{color}"/>')
        text(x+22, 104, label, 16, True, color)
    text(28, 142, "False alarm per check", 14, True)
    for t in (0, 25, 50, 75, 100):
        x = 245 + t*5.2
        text(x, 142, f"{t}%", 14, False, "#48606e", "middle")
        fig.append(f'<path d="M{x} 151v218" stroke="#d2dce2" />')
    for i, fp in enumerate((.001, .00035, .0001)):
        y = 176 + 76*i
        text(28, y+3, f"{100*fp:.3f}%", 18, True)
        text(28, y+26, "Hybrid best" if fp == .001 else "Local sensing best", 15)
        for j, mode in enumerate(("reward", "rank")):
            p = float(rows[fp, mode]["p_best"])
            pos = y + 25*j
            fig.append(f'<rect x="245" y="{pos-13}" width="{p*520:.3f}" height="17" '
                       f'rx="2" fill="{colors[j]}"/>')
            text(861, pos+2, f"{100*p:.2f}%", 16, True, colors[j], "end")
    text(28, 393, "Best means highest expected reward under the sensor model. Both rules see the same panels.",
         15, False, "#405565")
    fig.append("</g></svg>")
    (folder / "comparison.svg").write_text("\n".join(fig)+"\n", encoding="utf-8")


if __name__ == "__main__":
    plot(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))

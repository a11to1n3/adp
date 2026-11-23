"""Build blog/math-gdl-06-manifolds.ipynb from scripts/run_math_gdl_06_demos.py.

Usage (from the repo root): python3 scripts/make_math_gdl_04_notebook.py .
"""
import json
import re
import sys

root = sys.argv[1]
src = open(f"{root}/scripts/run_math_gdl_06_demos.py").read()

# Split the script at its "# ---- demo N" banners.
parts = re.split(r"\n# -+ (demo [^\n]*)\n", src)
setup, sections = parts[0], list(zip(parts[1::2], parts[2::2]))

setup = setup.split('"""', 2)[2]                          # drop the module docstring
setup = setup.replace('matplotlib.use("Agg")\n', "").replace('OUT = "assets/images"', 'OUT = "../assets/images"')

INTRO = """# Math for GDL, Part 6: manifolds and differential geometry

Companion notebook for `math-gdl-06-manifolds.html`, following **§4.3** of
Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

Same rules as before: every claim in the post has an `assert` here, and each demo ends with a
**Try it** exercise. Change the thing, predict which assert breaks, then run."""

NOTES = {
    "demo 1": ("Demo 1: the opening puzzle",
               "**Claims:** every wind field on the sphere mixed from a uniform flow, a stretch and a spin has calm "
               "points whose indices add up to 2, the Euler characteristic of the sphere (Poincaré–Hopf): two calm "
               "points for a pure flow or spin, six for a pure stretch, six for the Fig. 1 weather, and between 2 "
               "and 6 for 100 random mixtures. A torus carries a wind with no calm point. Also produces Fig. 1.",
               "# Try it: replace the spin axis SPIN by the stretch's middle axis (0, 1, 0). Do calm points merge?\n"
               "# Does the total change?"),
    "demo 2": ("Demo 2: charts and atlases",
               "**Claims:** stereographic projection is invertible away from its pole; the transition between the two "
               "charts is $u \\mapsto u/\\|u\\|^2$; the charts $x$ and $x^3$ on $\\mathbb{R}$ are not smoothly "
               "compatible, because the cube root's slope is unbounded at 0. Also produces Fig. 2.",
               "# Try it: write the transition from the north chart to a chart that projects from the point (1, 0, 0).\n"
               "# Is it still an inversion?"),
    "demo 3": ("Demo 3: tangent spaces, metrics and geodesics",
               "**Claims:** shortest paths along a 6,000-point mesh of the sphere are never shorter than "
               "$\\arccos(p \\cdot q)$ and at most 4% longer; the long arc of a great circle is a geodesic that a small "
               "push shortens, while the same push lengthens the short arc.",
               "# Try it: use 1,500 mesh points instead of 6,000. How much longer do mesh paths get?"),
    "demo 4": ("Demo 4: exponential and logarithmic maps",
               "**Claims:** the review's example $\\exp_p(\\epsilon, 0, 0) = (\\sin\\epsilon, 0, \\cos\\epsilon)$; "
               "$\\log_p$ undoes $\\exp_p$ for $\\|v\\| < \\pi$; the ordinary mean of 18 points lies inside the sphere; "
               "the Fréchet mean, found by alternating log and exp, is 11.3° from the projected ordinary mean and has "
               "a smaller sum of squared distances. Also produces Fig. 3.",
               "# Try it: move the far cluster from 2.2 to 0.5 radians. How far apart are the two means now?"),
    "demo 5": ("Demo 5: gauges",
               "**Claims:** an isotropic filter gives the same output in every gauge; an anisotropic edge filter's "
               "output depends on the gauge and flips sign under a half turn; a vector-valued filter gives the same "
               "tangent vector in every gauge. Also produces Fig. 4.",
               "# Try it: make the edge filter symmetric under a half turn, e.g. U[..., 0]**2 * gauss(U).\n"
               "# Which gauge angles now give the same output?"),
    "demo 6": ("Demo 6: product manifolds",
               "**Claims:** on $S^2 \\times S^1$, minimising the length of a 41-piece path gives "
               "$\\sqrt{d_{S^2}^2 + d_{S^1}^2}$ to four decimals, and random paths are longer, so the product "
               "distance formula is the geodesic distance (the review says the two generally differ).",
               "# Try it: use the sum d1 + d2 instead. Is any path that short?"),
}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [md(INTRO), code(setup)]
for banner, body in sections:
    key = re.match(r"demo \d+", banner).group(0)
    title, claim, tryit = NOTES[key]
    cells.append(md(f"## {title}\n\n{claim}"))
    cells.append(code(body.rstrip() + "\n\n" + tryit))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python", "version": "3"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(f"{root}/blog/math-gdl-06-manifolds.ipynb", "w"), indent=1, ensure_ascii=False)
print(f"wrote {len(cells)} cells")

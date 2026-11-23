"""Build blog/math-gdl-05-topology.ipynb from scripts/run_math_gdl_05_demos.py.

Usage (from the repo root): python3 scripts/make_math_gdl_04_notebook.py .
"""
import json
import re
import sys

root = sys.argv[1]
src = open(f"{root}/scripts/run_math_gdl_05_demos.py").read()

# Split the script at its "# ---- demo N" banners.
parts = re.split(r"\n# -+ (demo [^\n]*)\n", src)
setup, sections = parts[0], list(zip(parts[1::2], parts[2::2]))

setup = setup.split('"""', 2)[2]                          # drop the module docstring
setup = setup.replace('matplotlib.use("Agg")\n', "").replace('OUT = "assets/images"', 'OUT = "../assets/images"')

INTRO = """# Math for GDL, Part 5: topology and the manifold hypothesis

Companion notebook for `math-gdl-05-topology.html`, following **§4.1, §4.2 and §4.4** of
Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

Same rules as before: every claim in the post has an `assert` here, and each demo ends with a
**Try it** exercise. Change the thing, predict which assert breaks, then run."""

NOTES = {
    "demo 1": ("Demo 1: the opening puzzle",
               "**Claims:** the 720 rotations of a soft-edged F form a loop in $\\mathbb{R}^{1024}$; principal "
               "components need 7, 10 and 16 directions for 90%, 95% and 99% of the variance; every continuous "
               "1-number code (the first principal component, and 200 random ones) gives two opposite rotations the "
               "same value; a 2-number code keeps all rotations apart; joining each image to its two nearest "
               "neighbours gives a graph with exactly one loop. Also produces Fig. 1.",
               "# Try it: replace the F by a letter with a symmetry, e.g. keep only the first two strokes and\n"
               "# mirror them. Which asserts break, and why?"),
    "demo 2": ("Demo 2: topologies on a finite set",
               "**Claims:** there are 1, 4 and 29 topologies on sets of 1, 2 and 3 points; the discrete and trivial "
               "collections are topologies; $\\{\\emptyset, \\{a\\}, \\{b\\}, X\\}$ is not; any metric on a finite "
               "set gives the discrete topology.",
               "# Try it: count topologies on 4 points (it takes a little while). The answer is 355."),
    "demo 3": ("Demo 3: same nearness, different distances",
               "**Claims:** $\\|x\\|_\\infty \\le \\|x\\|_2 \\le \\|x\\|_1 \\le n\\|x\\|_\\infty$, so balls of the "
               "three norms nest inside each other and give the same open sets; the discrete metric does not. "
               "Also produces Fig. 2.",
               "# Try it: is the metric d(x, y) = min(|x - y|, 1) on R topologically the same as |x - y|?"),
    "demo 4": ("Demo 4: continuity without epsilons, and homeomorphisms",
               "**Claims:** the step function fails the open-preimage test at 0 while $x^2$ passes; "
               "$h(x) = x/(1-|x|)$ is a homeomorphism from $(-1, 1)$ onto $\\mathbb{R}$; radial projection is a "
               "homeomorphism from the cube's surface to the sphere.",
               "# Try it: is arctan a homeomorphism from R onto (-pi/2, pi/2)? Check both compositions."),
    "demo 5": ("Demo 5: why a circle is not a line",
               "**Claims:** removing any vertex leaves a cycle graph connected but splits a path graph; every "
               "continuous function on a circle takes equal values at some pair of opposite points.",
               "# Try it: does every continuous function on a circle also repeat a value at points 90 degrees apart?\n"
               "# Test it with g(t) = f(t) - f(t + pi/2)."),
    "demo 6": ("Demo 6: Euler characteristic and holes",
               "**Claims:** $\\chi$ is 1 for a point, disk and solid tetrahedron, 0 for a circle, annulus and "
               "torus, 2 for a sphere; Betti numbers satisfy $\\chi = b_0 - b_1 + b_2 - \\cdots$; disk and point, "
               "annulus and circle share $\\chi$, while circle and point, sphere and point do not. Also produces Fig. 3.",
               "# Try it: build a sphere with two handles (glue two tori). What do chi and the Betti numbers predict?"),
    "demo 7": ("Demo 7: the manifold hypothesis",
               "**Claims:** TwoNN estimates intrinsic dimension 0.97 for the rotating F, 1.92 for rotation plus "
               "scale, and over 100 for uniform noise; a little pixel noise inflates the estimate; the pixel-space "
               "midpoint of two rotations is as far from every rotated F as the endpoints are. Also produces Fig. 4.",
               "# Try it: vary the noise level from 0.001 to 0.1. At what noise does the loop stop looking 1-dimensional?"),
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
json.dump(nb, open(f"{root}/blog/math-gdl-05-topology.ipynb", "w"), indent=1, ensure_ascii=False)
print(f"wrote {len(cells)} cells")

"""Build blog/math-gdl-08-graphs.ipynb from scripts/run_math_gdl_08_demos.py.

Usage (from the repo root): python3 scripts/make_math_gdl_04_notebook.py .
"""
import json
import re
import sys

root = sys.argv[1]
src = open(f"{root}/scripts/run_math_gdl_08_demos.py").read()

# Split the script at its "# ---- demo N" banners.
parts = re.split(r"\n# -+ (demo [^\n]*)\n", src)
setup, sections = parts[0], list(zip(parts[1::2], parts[2::2]))

setup = setup.split('"""', 2)[2]                          # drop the module docstring
setup = setup.replace('matplotlib.use("Agg")\n', "").replace('OUT = "assets/images"', 'OUT = "../assets/images"')

INTRO = """# Math for GDL, Part 8: graphs

Companion notebook for `math-gdl-08-graphs.html`, following **§7** of
Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

Same rules as before: every claim in the post has an `assert` here, and each demo ends with a
**Try it** exercise. Change the thing, predict which assert breaks, then run."""

NOTES = {
    "demo 1": ("Demo 1: the opening puzzle",
               "**Claims:** WL colour refinement cannot separate the hexagon from two triangles, decalin from "
               "bicyclopentyl, or the cube from the Möbius ladder, but separates the path from the star; 200 random "
               "message-passing networks give the hexagon and the two triangles identical outputs; their Laplacian "
               "spectra are $0,1,1,3,3,4$ and $0,0,3,3,3,3$, and the spectrum separates all four pairs; triangle counts "
               "are 0 and 2. Also produces Fig. 1.",
               "# Try it: find a feature WL cannot compute that separates the cube from the Möbius ladder.\n"
               "# (Hint: count cycles of length 4, trace(A^4), or check bipartiteness.)"),
    "demo 2": ("Demo 2: graphs as matrices, paths and distances",
               "**Claims:** in the review's weighted example $d(1,3) = 3$ and the diameter is 6; shortest-path distance "
               "is a metric; reading the missing pairs as weight-0 edges drops $d(1,4)$ from 6 to 0.",
               "# Try it: make w(2,3) = 5. Which shortest paths and which diameter change?"),
    "demo 3": ("Demo 3: geometric graphs",
               "**Claims:** a 4-nearest-neighbour graph on two clusters has degrees from 4 to 8 and two connected "
               "pieces, so it is neither 4-regular nor connected; its homophily is 1.00.",
               "# Try it: move the clusters closer. At what distance does the graph become connected?"),
    "demo 4": ("Demo 4: permutations",
               "**Claims:** sum, mean and max readouts are permutation invariant; a message-passing layer is "
               "permutation equivariant; spectra and degree multisets survive relabelling.",
               "# Try it: replace the sum A @ X by a 'first neighbour only' rule. Is the layer still equivariant?"),
    "demo 5": ("Demo 5: the graph Laplacian",
               "**Claims:** $x^\\top L x$ is the sum of squared differences along edges; zero eigenvalues count "
               "connected pieces; on a cycle the eigenvectors are Fourier waves with eigenvalues "
               "$2 - 2\\cos(2\\pi k/N)$; $L/h^2$ approximates $-d^2/dx^2$; the normalised Laplacian's eigenvalues lie in "
               "$[0, 2]$, reaching 2 exactly for bipartite graphs.",
               "# Try it: add one edge to the hexagon to make an odd cycle. What happens to the top normalised eigenvalue?"),
    "demo 6": ("Demo 6: graph Fourier analysis",
               "**Claims:** on a 10 x 10 grid, a noisy signal is 49% off; keeping its 10 lowest graph frequencies "
               "gives 15%; heat flow smooths; a GCN step is one heat step and 200 of them flatten any signal to sqrt(degree); "
               "Laplacian eigenvectors are defined only up to sign, and up to a rotation "
               "when an eigenvalue repeats. Also produces Fig. 2.",
               "# Try it: keep the 10 HIGHEST frequencies instead. What does the result look like?"),
    "demo 7": ("Demo 7: graph homomorphisms",
               "**Claims:** homomorphisms $C_6 \\to K_3$, $P_{11} \\to C_{10}$ and $C_6 \\to K_2$ exist; no map sends a "
               "triangle onto a single edge, because a triangle is not bipartite.",
               "# Try it: is there a homomorphism from the Petersen graph to K_3? (It is 3-colourable.)"),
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
json.dump(nb, open(f"{root}/blog/math-gdl-08-graphs.ipynb", "w"), indent=1, ensure_ascii=False)
print(f"wrote {len(cells)} cells")

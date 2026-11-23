"""Build blog/math-gdl-03-spaces.ipynb from scripts/run_math_gdl_03_demos.py.

Usage (from the repo root): python3 scripts/make_math_gdl_03_notebook.py .
"""
import json
import re
import sys

root = sys.argv[1]
src = open(f"{root}/scripts/run_math_gdl_03_demos.py").read()

# Split the script at its "# ---- demo N" banners.
parts = re.split(r"\n# -+ (demo [^\n]*)\n", src)
setup, sections = parts[0], list(zip(parts[1::2], parts[2::2]))

setup = setup.split('"""', 2)[2]                          # drop the module docstring
setup = setup.replace('matplotlib.use("Agg")\n', "").replace('OUT = "assets/images"', 'OUT = "../assets/images"')

INTRO = """# Math for GDL, Part 3: vector spaces, norms, metrics, and inner products

Companion notebook for `math-gdl-03-spaces.html`, following **§1.3 and §2** of
Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

Same rules as Parts 1 and 2: every claim in the post has an `assert` here, and each demo ends with a
**Try it** exercise. Change the thing, predict which assert breaks, then run."""

NOTES = {
    "demo 1": ("Demo 1: the opening puzzle",
               "**Claim:** in Euclidean distance on 32 × 32 pixel arrays, an F moved three pixels to the right is "
               "farther from the original F than an E, a P, an L, or a blank image. Also produces Fig. 2.",
               "# Try it: move the F by 1 or 2 pixels instead of 3. Which images overtake it?\n"
               "# Then move it down (axis=0) instead of right. Does the puzzle still work?"),
    "demo 2": ("Demo 2: vector spaces",
               "**Claims:** $\\mathbb{R}^4$ (readings at four stations), real functions on $[0, 1]$, and the "
               "positive numbers with $u \\oplus v = uv$ and $a \\odot u = u^a$ all satisfy the eight axioms; in "
               "the last one the zero vector is the number 1 (Proposition 1). Probability vectors and unit "
               "vectors are not closed under addition. A vector's coordinates change with the basis.",
               "# Try it: on the positive numbers, use u + v as the addition instead of u * v.\n"
               "# Which axiom fails, and why can no choice of zero vector rescue it?"),
    "demo 3": ("Demo 3: tensors and Einstein summation",
               "**Claims:** $T_{ijk} v^j = M_{ik}$ for the review's $3\\times 2\\times 2$ tensor; `einsum` reproduces "
               "the dot product and matrix–vector product; a `[B, C, H, W]` batch adds and scales like one long "
               "vector; a $1\\times 1$ convolution is a single contraction over the channel index.",
               "# Try it: write a 3x3 convolution with einsum. Hint: first build the patches with\n"
               "# np.lib.stride_tricks.sliding_window_view."),
    "demo 4": ("Demo 4: norms",
               "**Claims:** $L_1$, $L_2$, $L_3$ and $L_\\infty$ satisfy the norm axioms, while $p = 1/2$ breaks the "
               "triangle inequality; rotations keep $L_2$ lengths, and among rotations only multiples of 90° keep "
               "$L_1$ lengths; permutations keep every $L_p$ length; $\\|\\sin\\|_{L_2[0, 2\\pi]} = \\sqrt{\\pi}$. "
               "Also produces Fig. 3.",
               "# Try it: which reflections of the plane keep L1 lengths? Test the reflection in the\n"
               "# diagonal, [[0, 1], [1, 0]], and the reflection in a line at 30 degrees."),
    "demo 5": ("Demo 5: metrics",
               "**Claims:** every norm induces a metric (Proposition 2); $\\sum_i \\sqrt{|u_i - v_i|}$ is a metric "
               "that comes from no norm; distance along the Earth is a metric on the stations, which are not "
               "vectors; squared Euclidean distance satisfies the triangle inequality only with $C = 2$; the "
               "minimum distance over all shifts is a pseudo-metric that puts the moved F at distance 0; "
               "Hausdorff distance ignores the order of points and is dominated by one outlier, unlike Chamfer.",
               "# Try it: is the minimum over shifts still symmetric if you only allow shifts to the right\n"
               "# by 0..3 pixels (not a group)? Find a pair of images where it breaks."),
    "demo 6": ("Demo 6: inner products",
               "**Claims:** the dot product, $\\operatorname{tr}(AB^\\top)$ and $\\int f g$ are inner products and obey "
               "Cauchy–Schwarz; Pearson correlation is the cosine of the angle between centered vectors; the "
               "parallelogram law holds for $L_2$ and fails for $L_1$ and $L_\\infty$; polarization recovers the dot "
               "product; Pythagoras holds for orthogonal vectors, and without orthogonality the inequality can go "
               "either way; orthogonal matrices keep inner products; and a different inner product gives a "
               "different gradient (a preview of Part 4).",
               "# Try it: build <u, v> = u @ A @ v for a symmetric matrix A. For which A is it an inner product?\n"
               "# Try A = [[2, 1], [1, 2]] and A = [[1, 2], [2, 1]]."),
    "demo 7": ("Demo 7: high dimensions",
               "**Claims:** the cosine between two random vectors in $d$ dimensions has spread $\\approx 1/\\sqrt d$; "
               "10,000 random directions in 1,000 dimensions are all at least 78° apart; for random queries and "
               "keys, $q\\cdot k$ has variance $d$, and dividing by $\\sqrt d$ keeps softmax from collapsing onto one "
               "key. Also produces Fig. 4.",
               "# Try it: replace rng.normal by rng.random (entries in [0, 1], not centered).\n"
               "# Are random vectors still nearly orthogonal? Why not?"),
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
json.dump(nb, open(f"{root}/blog/math-gdl-03-spaces.ipynb", "w"), indent=1, ensure_ascii=False)
print(f"wrote {len(cells)} cells")

"""Build blog/math-gdl-02-groups.ipynb from scripts/run_math_gdl_02_demos.py.

Usage (from the repo root): python3 scripts/make_math_gdl_02_notebook.py .
"""
import json
import re
import sys

root = sys.argv[1]
src = open(f"{root}/scripts/run_math_gdl_02_demos.py").read()

# Split the script at its "# ---- demo N" banners.
parts = re.split(r"\n# -+ (demo [^\n]*)\n", src)
setup, sections = parts[0], list(zip(parts[1::2], parts[2::2]))

setup = setup.split('"""', 2)[2]                          # drop the module docstring
setup = setup.replace('matplotlib.use("Agg")\n', "").replace('OUT = "assets/images"', 'OUT = "../assets/images"')

INTRO = """# Math for GDL, Part 2 — groups, actions, and equivariance

Companion notebook for `math-gdl-02-groups.html`, following **§1.2** of
Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

Same rules as Part 1: every claim in the post has an `assert` here, and each demo ends with a
**Try it** exercise. Change the thing, predict which assert breaks, then run."""

NOTES = {
    "demo 1": ("Demo 1: groups by brute force",
               "**Claims:** the four rotations of a square, $C_4$, form an abelian group; the six "
               "permutations of three items, $S_3$, form a group that is *not* abelian; $C_2 \\le C_4$; "
               "and rotations of 3D space do not commute (a margin note in the review says they do).",
               "# Try it: replace rot by (a - b) % 360. Which group axiom fails first?\n"
               "# Then check: do Rx(pi) and Ry(pi) commute? (Some pairs commute even in a non-abelian group.)"),
    "demo 2": ("Demo 2: homomorphisms",
               "**Claims:** $\\varphi: C_4 \\to \\mathbb{Z}_4$ is an isomorphism; $\\psi: C_4 \\to C_2$ is a "
               "homomorphism that is not injective (demo 3 checks that it records whether a rotation swaps "
               "the square's diagonals); both send identity to identity and inverses to inverses "
               "(Proposition 2); and sending each rotation to its $2\\times 2$ matrix is a representation.",
               "# Try it: set psi[90] = 0. Is psi still a homomorphism? Which pair (a, b) breaks it?"),
    "demo 3": ("Demo 3: group actions, and why the inverse matters",
               "**Claims:** $C_4$ acts on the corners of a square; $S_3$ acts on functions by "
               "$(g\\cdot f)(x) = f(g^{-1}\\cdot x)$. Without the inverse, the order of composition reverses, "
               "so compatibility fails for exactly the 18 pairs of elements that don't commute.",
               "# Try it: replace act_fn by act_bad in the compatibility check. Which pairs (g, a) fail,\n"
               "# and do they have anything in common?"),
    "demo 4": ("Demo 4: orbits",
               "**Claims:** the orbit of a corner under $C_4$ is all four corners; the orbit of a temperature "
               "snapshot under $S_4$ has $4! = 24$ points when all four readings differ.",
               "# Try it: make two stations report the same temperature. How many points does the orbit have now?"),
    "demo 5": ("Demo 5: invariance and equivariance",
               "**Claims:** the mean temperature is $S_4$-invariant; centering ($t \\mapsto t - \\bar t$) is "
               "$S_4$-equivariant; an equivariant map after an equivariant one is equivariant, and an invariant "
               "map after an equivariant one is invariant (Proposition 3).",
               "# Try it: is t -> t / t.max() equivariant? Is t -> t.std() invariant? Predict, then test."),
    "demo 6": ("Demo 6: shift-equivariant linear maps are exactly convolutions",
               "**Claims:** the linear maps $W$ with $WP = PW$ ($P$ = cyclic shift) form an $n$-dimensional "
               "space, and every one of them is a circular convolution (Proposition 4). On a $6\\times 6$ grid "
               "that wraps around, the maps commuting with both row and column shifts form a 36-dimensional "
               "space: one full-size filter. Also produces Fig. 3.",
               "# Try it: replace W by rng.normal(size=(n, n)) and test W @ P == P @ W. Then make the\n"
               "# convolution kernel longer than 3 taps. Does equivariance survive?"),
    "demo 7": ("Demo 7: the review's group convolution formula",
               "**Claim:** $(f\\star\\psi)(x) = \\sum_g f(g\\cdot x)\\,\\psi(g^{-1})$ is equivariant when $G$ is "
               "abelian ($C_8$ here) but not for the non-abelian $S_3$, under either convention for how a "
               "group acts on functions.",
               "# Try it: test the formula on C4 acting on the square's corners. Abelian or not, what do you expect?"),
    "demo 8": ("Demo 8: an orbit through an equivariant network (Fig. 1)",
               "**Claims:** a circular $3\\times 3$ convolution whose kernel looks the same after a 90° turn, "
               "followed by ReLU, is $C_4$-equivariant; summing its output is $C_4$-invariant.",
               "# Try it: replace K by a kernel that changes under a 90-degree turn, such as\n"
               "# [[0, 1, 0], [0, -2, 1], [0, 0, 0]]. Which assert fails?"),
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
json.dump(nb, open(f"{root}/blog/math-gdl-02-groups.ipynb", "w"), indent=1, ensure_ascii=False)
print(f"wrote {len(cells)} cells")

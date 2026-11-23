"""Build blog/math-gdl-07-spectral.ipynb from scripts/run_math_gdl_07_demos.py.

Usage (from the repo root): python3 scripts/make_math_gdl_04_notebook.py .
"""
import json
import re
import sys

root = sys.argv[1]
src = open(f"{root}/scripts/run_math_gdl_07_demos.py").read()

# Split the script at its "# ---- demo N" banners.
parts = re.split(r"\n# -+ (demo [^\n]*)\n", src)
setup, sections = parts[0], list(zip(parts[1::2], parts[2::2]))

setup = setup.split('"""', 2)[2]                          # drop the module docstring
setup = setup.replace('matplotlib.use("Agg")\n', "").replace('OUT = "assets/images"', 'OUT = "../assets/images"')

INTRO = """# Math for GDL, Part 7: functional analysis and spectral theory

Companion notebook for `math-gdl-07-spectral.html`, following **§5 and §6** of
Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

Same rules as before: every claim in the post has an `assert` here, and each demo ends with a
**Try it** exercise. Change the thing, predict which assert breaks, then run."""

NOTES = {
    "demo 1": ("Demo 1: the opening puzzle",
               "**Claims:** heat blur for $t = 0.002$ plus noise $10^{-4}$ leaves the signal 10% off; the exact "
               "inverse is off by a factor of about $9 \\times 10^8$; keeping frequencies up to 58 gives 5.7%; with no "
               "added noise, rounding error alone ruins the inverse at $t = 0.005$. Also produces Fig. 1.",
               "# Try it: double the blur time to 0.004. Where does the best cutoff move, and how good is it?"),
    "demo 2": ("Demo 2: completeness",
               "**Claims:** Newton's rationals for $\\sqrt 2$ are Cauchy with no rational limit; $\\tanh(kx)$ is Cauchy "
               "in $L^2[-1, 1]$ and converges to the discontinuous sign function. Also produces Fig. 2.",
               "# Try it: measure the distances with the maximum norm instead of L2. Does tanh(kx) still converge?"),
    "demo 3": ("Demo 3: orthonormal bases",
               "**Claims:** the review's basis $1, \\sin(10\\pi x), \\cos(\\pi x)$ is not orthonormal, so inner products give "
               "$[2, 8.436, 0.593]$ instead of $[2, 17, -1]$; the Gram matrix repairs it; the scaled DFT is unitary "
               "(Parseval); a Fourier series over $n \\ge 1$ misses constants.",
               "# Try it: orthonormalise the review's three functions with Gram-Schmidt. What are f's coordinates now?"),
    "demo 4": ("Demo 4: operators",
               "**Claims:** differentiation stretches $\\sin(nx)$ by exactly $n$, so it is unbounded; heat flow never "
               "increases the norm; a linear functional on $\\mathbb{R}^N$ is the inner product with $(\\varphi(e_i))_i$.",
               "# Try it: what is the operator norm of heat flow for time t? Which signal attains it?"),
    "demo 5": ("Demo 5: the spectral theorem",
               "**Claims:** a symmetric matrix has real eigenvalues and orthonormal eigenvectors; a lopsided "
               "convolution becomes diagonal in the Fourier basis, with its filter's Fourier transform on the diagonal; "
               "the discrete Laplacian's eigenvalues are $-(2\\sin(\\pi k/N)/h)^2$, about $-k^2$ for small $k$. "
               "Also produces Fig. 3.",
               "# Try it: build a matrix that is NOT a convolution (e.g. random). Is F A F* still diagonal?"),
    "demo 6": ("Demo 6: singular values",
               "**Claims:** a rotation has eigenvalues $e^{\\pm i\\theta}$ and singular values 1; $-I$ has determinant "
               "$+1$; heat flow's singular values are all positive but tend to 0 (compact, infinite rank); truncated "
               "SVD error equals the next singular value.",
               "# Try it: compute the singular values of the derivative matrix on the grid. Do they tend to 0?"),
    "demo 7": ("Demo 7: the heat equation and the cutoff",
               "**Claims:** step-by-step heat flow matches the Fourier solution on the grid, and the continuous one to within 0.004; the heat kernel is "
               "positive with total mass 1; the best cutoffs are 75, 58 and 33 for noise $10^{-6}$, $10^{-4}$, "
               "$10^{-2}$. Also produces Fig. 4.",
               "# Try it: replace the hard cutoff by the smooth filter exp(n^2 t) / (1 + alpha exp(2 n^2 t)).\n"
               "# Which alpha works best for noise 1e-4?"),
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
json.dump(nb, open(f"{root}/blog/math-gdl-07-spectral.ipynb", "w"), indent=1, ensure_ascii=False)
print(f"wrote {len(cells)} cells")

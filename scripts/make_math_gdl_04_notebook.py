"""Build blog/math-gdl-04-calculus.ipynb from scripts/run_math_gdl_04_demos.py.

Usage (from the repo root): python3 scripts/make_math_gdl_04_notebook.py .
"""
import json
import re
import sys

root = sys.argv[1]
src = open(f"{root}/scripts/run_math_gdl_04_demos.py").read()

# Split the script at its "# ---- demo N" banners.
parts = re.split(r"\n# -+ (demo [^\n]*)\n", src)
setup, sections = parts[0], list(zip(parts[1::2], parts[2::2]))

setup = setup.split('"""', 2)[2]                          # drop the module docstring
setup = setup.replace('matplotlib.use("Agg")\n', "").replace('OUT = "assets/images"', 'OUT = "../assets/images"')

INTRO = """# Math for GDL, Part 4: gradients, divergence, and the Laplacian

Companion notebook for `math-gdl-04-calculus.html`, following **§3** of
Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

Same rules as before: every claim in the post has an `assert` here, and each demo ends with a
**Try it** exercise. Change the thing, predict which assert breaks, then run."""

NOTES = {
    "demo 1": ("Demo 1: the opening puzzle",
               "**Claims:** with the best fixed step size, gradient descent on a two-input linear model needs 7 "
               "steps when both inputs are in metres, 571 when one is in decimetres, 57,001 in centimetres, and "
               "more than 200,000 in millimetres. Scaling each coordinate by its own curvature brings every case "
               "back to 5 steps; using the full curvature matrix needs 1. Also produces Fig. 1.",
               "# Try it: make the two inputs correlated, e.g. X[:, 1] = 0.9 * X[:, 0] + 0.1 * X[:, 1].\n"
               "# Does per-coordinate scaling still rescue gradient descent? Why not?"),
    "demo 2": ("Demo 2: continuity, Lipschitz constants, smoothness",
               "**Claims:** $|x|$ is 1-Lipschitz but not differentiable at 0; $\\sqrt{x}$ is continuous but not "
               "Lipschitz near 0; $x^2\\sin(1/x)$ is differentiable but its derivative is not continuous at 0; a "
               "ReLU network is Lipschitz with constant at most the product of its layers' spectral norms.",
               "# Try it: replace ReLU by tanh in `net`. Is the same bound still valid? (tanh is also 1-Lipschitz.)"),
    "demo 3": ("Demo 3: the gradient needs an inner product",
               "**Claims:** the directional derivative is $\\langle \\nabla f, d\\rangle$; under "
               "$\\langle u, v\\rangle_M = u^\\top M v$ the gradient is $M^{-1}$ times the vector of partial "
               "derivatives, here turned by 46°; the steepest unit step is $-\\nabla f/\\|\\nabla f\\|$ for $L_2$, "
               "$-\\operatorname{sign}(\\nabla f)$ for $L_\\infty$, and one coordinate for $L_1$. Also produces Fig. 2.",
               "# Try it: what is the steepest step for g = [0.5, -0.5] under L1? (Two corners tie.)"),
    "demo 4": ("Demo 4: finite differences in floating point",
               "**Claims:** forward differences have error proportional to $h$, central differences to $h^2$, "
               "until rounding error takes over; the best $h$ is near $10^{-8}$ (forward) and $10^{-5}$ (central). "
               "Also produces Fig. 3.",
               "# Try it: use float32 (np.float32(x0 + hs)). Where do the best step sizes move?"),
    "demo 5": ("Demo 5: the chain rule and backpropagation",
               "**Claims:** a backward pass that multiplies Jacobians from the loss end reproduces every partial "
               "derivative of a small network; the Jacobian of a composition is the product of Jacobians.",
               "# Try it: count multiplications. How many does the backward pass need, compared with\n"
               "# 2 forward passes per weight for central differences?"),
    "demo 6": ("Demo 6: integrals",
               "**Claims:** left Riemann sums converge like $1/N$ and midpoint sums like $1/N^2$, to the value "
               "$e - 1$ given by the fundamental theorem of calculus.",
               "# Try it: integrate abs(x - 0.5) on [0, 1]. Does the midpoint rule keep its 1/N^2 rate?"),
    "demo 7": ("Demo 7: divergence and the divergence theorem",
               "**Claims:** for $F = (x^2, xy)$ on the unit square both sides of the divergence theorem equal "
               "$3/2$; $\\langle \\nabla f, F\\rangle = -\\langle f, \\operatorname{div} F\\rangle$ when $f$ vanishes "
               "on the boundary, and otherwise the two sides differ by exactly the boundary term.",
               "# Try it: pick F with F . n = 0 on the boundary instead (e.g. F = (sin(pi x), 0)) and g = 1 + x."),
    "demo 8": ("Demo 8: the Laplacian",
               "**Claims:** with $\\Delta = \\operatorname{div}\\nabla$, $\\langle f, \\Delta f\\rangle = "
               "-\\|\\nabla f\\|^2 \\le 0$ (the review drops the minus sign); the 5-point stencil (Part 2's kernel) "
               "divided by $h^2$ approximates $\\Delta$; the Laplacian is rotation-invariant; heat flow lowers the "
               "Dirichlet energy at every step and blows up for steps above $1/4$. Also produces Fig. 4.",
               "# Try it: run heat flow with step 0.25 exactly. Stable or not?"),
    "demo 9": ("Demo 9: gradient descent on a quadratic",
               "**Claims:** gradient descent converges exactly when $\\eta < 2/L$; with the best fixed step the "
               "error shrinks by $(\\kappa - 1)/(\\kappa + 1)$ per step; natural-gradient steps give the same "
               "predictions in metres and in centimetres.",
               "# Try it: with kappa = 25, how many steps does the best fixed step need to shrink the error\n"
               "# by 10^6? Compare with log(1e-6) / log(24 / 26)."),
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
json.dump(nb, open(f"{root}/blog/math-gdl-04-calculus.ipynb", "w"), indent=1, ensure_ascii=False)
print(f"wrote {len(cells)} cells")

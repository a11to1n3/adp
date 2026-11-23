"""Run the Math for GDL Part 1 demos end to end and save the hypothesis-class figure.

Mirrors blog/math-gdl-01-sets-maps.ipynb. Run from the repo root:
    python3 scripts/run_math_gdl_01_demos.py
"""
from collections import Counter
from itertools import product

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)

STATIONS = {"aachen", "berlin", "cologne", "dresden"}

# ---------------------------------------------------------------- demo 1: composition
W1, b1 = rng.normal(size=(3, 2)), rng.normal(size=3)
W2, b2 = rng.normal(size=(1, 3)), rng.normal(size=1)

f1 = lambda x: np.maximum(W1 @ x + b1, 0.0)   # f1 : R^2 -> R^3
f2 = lambda h: W2 @ h + b2                    # f2 : R^3 -> R^1


def compose(g, f):
    """(g o f)(x) = g(f(x)) - that's the entire definition."""
    return lambda x: g(f(x))


network = compose(f2, f1)
x = rng.normal(size=2)
assert np.allclose(network(x), f2(f1(x)))

f3 = lambda y: np.tanh(y)
left = compose(compose(f3, f2), f1)
right = compose(f3, compose(f2, f1))
assert np.allclose(left(x), right(x))
print("demo 1 OK - a 'deep' network is nested maps:", network(x))

# ------------------------------- demo 1b: theta -> f_theta is not injective
# Permuting the hidden units changes the parameters but not the function.
perm = np.array([2, 0, 1])
f1_perm = lambda x: np.maximum(W1[perm] @ x + b1[perm], 0.0)
f2_perm = lambda h: W2[:, perm] @ h + b2
network_perm = compose(f2_perm, f1_perm)

check_rng = np.random.default_rng(0)               # separate stream: demo 4's figure stays fixed
assert not np.allclose(W1[perm], W1)              # different parameters...
for _ in range(100):                              # ...same map, at every input tried
    z = check_rng.normal(size=2)
    assert np.allclose(network(z), network_perm(z))
print("demo 1b OK - permuted hidden units, identical function")

# ReLU is positively homogeneous: relu(c*z) = c*relu(z) for c > 0. So scaling one
# hidden unit's incoming weights and bias by c and its outgoing weight by 1/c also
# leaves the function unchanged - for every c > 0, a continuum of duplicates.
for c in (0.1, 2.5, 40.0):
    W1s, b1s, W2s = W1.copy(), b1.copy(), W2.copy()
    W1s[0], b1s[0], W2s[:, 0] = c * W1[0], c * b1[0], W2[:, 0] / c
    scaled = compose(lambda h: W2s @ h + b2, lambda x: np.maximum(W1s @ x + b1s, 0.0))
    for _ in range(100):
        z = check_rng.normal(size=2)
        assert np.allclose(network(z), scaled(z))
print("demo 1b OK - rescaled a hidden unit by c in {0.1, 2.5, 40}, identical function")

# The wrong-order composition f1 o f2 fails at the junction: f2 returns a vector in
# R^1, but f1 expects R^2. (Feeding an R^3 input, which f2 does accept.)
try:
    compose(f1, f2)(check_rng.normal(size=3))
    raise AssertionError("expected a shape error")
except ValueError:
    print("demo 1b OK - compose(f1, f2) fails where f2's codomain meets f1's domain")

# ------------------------------------------- demo 2: injective / surjective by brute force
def is_injective(f):
    """No two inputs share an output."""
    return len(set(f.values())) == len(f)


def is_surjective(f, codomain):
    """Every element of the codomain is actually hit."""
    return set(f.values()) == set(codomain)


label = {"aachen": "warm", "berlin": "cold", "cologne": "warm", "dresden": "cold"}

assert not is_injective(label)                    # aachen and cologne collide
assert is_surjective(label, {"cold", "warm"})     # both labels are used

# Codomain vs image: the codomain is the target set you DECLARE; the image is
# the set of values you actually REACH. Surjective just means image == codomain.
image = set(label.values())
assert image.issubset({"cold", "warm"})           # always true, by definition
assert is_surjective(label, {"cold", "warm"}) == (image == {"cold", "warm"})

# Pigeonhole: 4 stations into 2 labels - some label must repeat, so NO map
# STATIONS -> {cold, warm} can be injective.
for values in product(["cold", "warm"], repeat=4):
    f = dict(zip(sorted(STATIONS), values))
    assert not is_injective(f)
print("demo 2 OK - all", 2 ** 4, "possible labelings checked: none injective")

# -------------------------------------- demo 3: a dataset is a subset of a Cartesian product
full_product = set(product(sorted(STATIONS), ["cold", "warm"]))
assert len(full_product) == 8                     # |X x Y| = |X| * |Y|

graph = {(s, label[s]) for s in STATIONS}         # the graph of the labeling map
assert graph.issubset(full_product)               # a dataset lives inside X x Y

counts = Counter(s for s, _ in graph)
assert all(counts[s] == 1 for s in STATIONS)      # each input exactly once = a function
print("demo 3 OK - the labeling's graph is a 4-pair subset of an 8-pair product")

# ------------------------------------------------ demo 4: the hypothesis-class trade-off
# Resample many datasets from the same quadratic, fit each class to every one,
# and measure how far the average fit is from the truth (bias^2) and how much
# the fits scatter around their average (variance).
true_f = lambda t: 1.4 * t ** 2 - 0.3 * t - 0.4
xs = np.linspace(-1.0, 1.0, 5)                    # same 5 inputs every time
NOISE, N_DATASETS, N_SHOWN = 0.25, 2000, 20
grid = np.linspace(-1.15, 1.15, 200)
inside = np.abs(grid) <= 1.0                      # score only where there is data


def fitted_curves(deg):
    """One least-squares fit per independent noisy dataset, evaluated on the grid."""
    curves = []
    for _ in range(N_DATASETS):
        ys = true_f(xs) + NOISE * rng.normal(size=xs.size)
        curves.append(np.polyval(np.polyfit(xs, ys, deg), grid))
    return np.array(curves)


classes = [("Lines (2 parameters)", 1), ("Cubics (4 parameters)", 3),
           ("Quartics (5 parameters)", 4)]
plt.rcParams.update({"font.size": 14})          # legible at article width (~730 px)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True, constrained_layout=True)
stats = {}
for ax, (title, deg) in zip(axes, classes):
    curves = fitted_curves(deg)
    bias2 = np.mean((curves.mean(axis=0) - true_f(grid))[inside] ** 2)
    var = np.mean(curves.var(axis=0)[inside])
    # The decomposition is exact: mean squared error to the truth = bias^2 + variance.
    assert np.isclose(np.mean((curves - true_f(grid))[:, inside] ** 2), bias2 + var)
    stats[deg] = (bias2, var)
    for i, c in enumerate(curves[:N_SHOWN]):
        ax.plot(grid, c, color="#1d4ed8", alpha=0.35, lw=1.0,
                label="least-squares fit, one per dataset" if i == 0 else None)
    ax.plot(grid, true_f(grid), color="black", ls="--", lw=1.8, label="true function")
    ax.plot(xs, np.full_like(xs, -1.35), "|", color="#b91c1c", ms=10, mew=2,
            label="input locations")
    ax.set_title(f"{title}\nbias² = {bias2:.3f}   variance = {var:.3f}", fontsize=14)
    ax.set_xlabel("x")
    ax.set_ylim(-1.5, 3.0)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("f(x)")
axes[0].legend(frameon=False, fontsize=11.5, loc="upper left")

# The trade-off, as numbers: bias falls to zero, variance keeps rising.
(b1_, v1_), (b3_, v3_), (b4_, v4_) = stats[1], stats[3], stats[4]
assert b1_ > 10 * b3_ and b3_ < 1e-3 and b4_ < 1e-3   # cubics and quartics contain the truth
assert v1_ < v3_ < v4_                                 # bigger class, more scatter
assert b3_ + v3_ < b1_ + v1_ and b3_ + v3_ < b4_ + v4_ # the middle class wins on total

# Least squares is linear in the data, so bias^2 and variance also have exact formulas (the in-page
# widget uses them). The 2,000-dataset estimates above agree with them to within 0.005.
for deg in (1, 3, 4):
    X = np.vander(xs, deg + 1)
    Hm = np.vander(grid, deg + 1) @ np.linalg.pinv(X)
    exact_b = np.mean((Hm @ true_f(xs) - true_f(grid))[inside] ** 2)
    exact_v = NOISE ** 2 * np.mean((Hm ** 2).sum(axis=1)[inside])
    assert abs(exact_b - stats[deg][0]) < 0.005 and abs(exact_v - stats[deg][1]) < 0.005
for deg, (b, v) in stats.items():
    print(f"  degree {deg}: bias^2 = {b:.3f}, variance = {v:.3f}, total = {b + v:.3f}")

out = "assets/images/blog-math-gdl-01-hypothesis-class.png"
fig.savefig(out, dpi=150)
w, h = fig.get_size_inches() * 150
print(f"demo 4 OK - figure saved to {out} ({int(w)}x{int(h)} px)")

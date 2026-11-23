"""Run the Math for GDL Part 5 demos end to end and save the post's figures.

Mirrors blog/math-gdl-05-topology.ipynb. Run from the repo root:
    python3 scripts/run_math_gdl_05_demos.py
"""
from itertools import chain, combinations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14})
rng = np.random.default_rng(5)
OUT = "assets/images"
BLUE, RED, GREY, INK = "#1d4ed8", "#b91c1c", "#6b7280", "#111827"


def sq_dists(A, B):
    """Squared Euclidean distances between the rows of A and the rows of B."""
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)


# ------------------------------------------------------------- demo 1: the opening puzzle
# A letter F drawn with soft edges on a 32 x 32 grid, so that rotating it by any angle gives an
# image that changes continuously with the angle. Each image is a point in R^1024.
N = 32
grid = (np.arange(N) + 0.5) / N * 2 - 1
GX, GY = np.meshgrid(grid, -grid)
STROKES = [(-0.45, -0.2, -0.7, 0.7), (-0.45, 0.45, 0.45, 0.7), (-0.45, 0.25, -0.05, 0.2)]   # x0, x1, y0, y1
EDGE = 0.05


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def letter_f(theta, scale=1.0):
    """The F rotated anticlockwise by theta (radians) and scaled, as a 32 x 32 image in [0, 1]."""
    c, s = np.cos(theta), np.sin(theta)
    x, y = (c * GX + s * GY) / scale, (-s * GX + c * GY) / scale
    ink = [sigmoid((x - x0) / EDGE) * sigmoid((x1 - x) / EDGE) * sigmoid((y - y0) / EDGE) * sigmoid((y1 - y) / EDGE)
           for x0, x1, y0, y1 in STROKES]
    return 1 - np.prod([1 - k for k in ink], axis=0)


ANGLES = np.arange(720) * np.pi / 360                 # every half degree
IMAGES = np.array([letter_f(t).ravel() for t in ANGLES])
step = np.linalg.norm(IMAGES[1] - IMAGES[0])
sep = np.abs(np.arange(720)[:, None] - np.arange(720)[None, :])
sep = np.minimum(sep, 720 - sep)                      # angular separation in half degrees
far = sep >= 20                                       # at least 10 degrees apart
pix = np.sqrt(sq_dists(IMAGES, IMAGES))
assert pix[far].min() > 15 * step                     # different rotations give clearly different images: a loop

# Principal components (the best flat approximations) need many directions for this curved loop.
MEAN = IMAGES.mean(0)
U, S, Vt = np.linalg.svd(IMAGES - MEAN, full_matrices=False)
var = S**2 / np.sum(S**2)
# The first two components tie (27.5% of the variance each), so only the plane they span is defined;
# different linear algebra libraries return different bases of it. Fix one: code 1 points at the
# upright F, code 2 at the F turned by 90 degrees.
assert abs(var[0] - var[1]) < 1e-3 and var[1] - var[2] > 0.1
_v = Vt[:2] @ (IMAGES[0] - MEAN)
AXES = np.array([_v @ Vt[:2], np.array([-_v[1], _v[0]]) @ Vt[:2]]) / np.linalg.norm(_v)
if AXES[1] @ (IMAGES[180] - MEAN) < 0:
    AXES[1] *= -1
assert round(var[0], 3) == 0.275 and round(var[1], 3) == 0.275
need = [int(np.searchsorted(np.cumsum(var), q) + 1) for q in (0.9, 0.95, 0.99)]
assert need == [7, 10, 16]
assert abs(var[0] - var[1]) < 1e-3 and abs(var[2] - var[3]) < 1e-3   # components come in pairs (cos, sin)
CODES = (IMAGES - MEAN) @ AXES.T                      # a 1-number code (first column) and a 2-number code

# A 1-number code must give two different rotations the same number. For any continuous code c,
# g(t) = c(t) - c(t + pi) satisfies g(t + pi) = -g(t), so g changes sign and has a zero.
def code1(theta):
    return (letter_f(theta).ravel() - MEAN) @ AXES[0]


def antipodal_zero(code, lo=0.0, hi=np.pi):
    g = lambda t: code(t) - code(t + np.pi)
    assert g(lo) * g(hi) <= 0                         # g(pi) = -g(0)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if g(lo) * g(mid) <= 0 else (mid, hi)
    return lo


twin = antipodal_zero(code1)
assert abs(code1(twin) - code1(twin + np.pi)) < 1e-9
assert abs(np.degrees(twin) - 90) < 0.5               # the upright-ish pair: 90 and 270 degrees
# Another equally valid basis of the tied plane (turned by 90 degrees) moves the pair to 0 and 180.
alt = antipodal_zero(lambda t: (letter_f(t).ravel() - MEAN) @ AXES[1])
assert min(abs(np.degrees(alt)), abs(np.degrees(alt) - 180)) < 0.5
# The same happens for every continuous 1-number code we try: random linear and nonlinear ones.
for _ in range(100):
    w, a = rng.normal(size=1024), rng.normal(size=(8, 1024)) / 10
    for code in (lambda t: letter_f(t).ravel() @ w,
                 lambda t: np.tanh(a @ letter_f(t).ravel()).sum() + np.sin(letter_f(t).ravel() @ w)):
        t0 = antipodal_zero(code)
        assert abs(code(t0) - code(t0 + np.pi)) < 1e-8
# With two numbers there is room: the 2-number code keeps rotations 10 degrees apart well separated.
c2 = np.sqrt(sq_dists(CODES, CODES))
assert c2[far].min() > 15 * np.median(np.diag(c2, 1))
# The loop is visible in the data alone: joining each image to its two nearest neighbours gives one cycle.
nn = np.argsort(pix + np.eye(720) * 1e9, axis=1)[:, :2]
edges = {tuple(sorted((i, j))) for i in range(720) for j in nn[i]}
V, E = 720, len(edges)
parent = list(range(V))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i
for i, j in edges:
    parent[find(i)] = find(j)
C = len({find(i) for i in range(V)})
assert (V, E, C) == (720, 720, 1) and E - V + C == 1  # one component, one independent loop
print(f"demo 1 OK - loop in R^1024; PCA needs {need} components for 90/95/99%; a 1-number code repeats at "
      f"{np.degrees(twin):.1f} and {np.degrees(twin) + 180:.1f} degrees; 2 numbers separate; neighbour graph has 1 loop")

# Fig. 1 (static fallback): the 2-number code as a loop, and the 1-number code against the angle.
from matplotlib.offsetbox import AnnotationBbox, OffsetImage


def thumb(ax, theta, xy, xybox, colour=INK):
    box = OffsetImage(np.clip(1 - letter_f(theta), 0, 1), cmap="gray", zoom=1.25, norm=matplotlib.colors.Normalize(0, 1))
    ax.add_artist(AnnotationBbox(box, xy, xybox=xybox, boxcoords="offset points", frameon=True, pad=0.15,
                                 bboxprops=dict(edgecolor=colour, lw=1.2), arrowprops=dict(arrowstyle="-", color=colour, lw=0.8)))


fig, (axl, axr) = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.3]})
deg = np.degrees(ANGLES)
axl.scatter(CODES[:, 0], CODES[:, 1], c=deg, cmap="twilight", s=6)
for k, d in [(0, 0), (180, 90), (360, 180), (540, 270)]:
    x, y = CODES[k]
    axl.plot([x], [y], "o", color=INK, ms=5, zorder=4)
    u = np.array([x, y]) / np.hypot(x, y)
    thumb(axl, ANGLES[k], (x, y), tuple(u * 52))
    axl.annotate(f"{d}°", (x, y), xytext=tuple(u * 20 + np.array([-u[1], u[0]]) * 16), textcoords="offset points",
                 ha="center", va="center", fontsize=12)
lim = np.abs(CODES).max() * 2.05
axl.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="code 1", ylabel="code 2")
axl.set_title("Two numbers: a loop, no repeats", loc="left", fontsize=14)
axr.plot(deg, CODES[:, 0], color=INK, lw=2)
c90 = code1(twin)
axr.axhline(c90, color=RED, lw=1.2, ls="--")
for d, dx, lx in ((np.degrees(twin), 62, -20), (np.degrees(twin) + 180, -62, 20)):
    axr.plot([d], [c90], "o", color=RED, ms=8, zorder=4)
    axr.annotate(f"{d:.0f}°", (d, c90), xytext=(lx, -22), textcoords="offset points", ha="center", color=RED, fontsize=12)
    thumb(axr, np.radians(d), (d, c90), (dx, 78), RED)
axr.set(xlim=(0, 360), xticks=range(0, 361, 90), xlabel="rotation angle (degrees)", ylabel="code 1",
        ylim=(CODES[:, 0].min() - 0.8, CODES[:, 0].max() + 1.0))
axr.set_title("One number: different rotations, same code", loc="left", fontsize=14)
fig.savefig(f"{OUT}/blog-math-gdl-05-loop.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 2: topologies on a finite set
def powerset(xs):
    xs = list(xs)
    return [frozenset(c) for c in chain.from_iterable(combinations(xs, r) for r in range(len(xs) + 1))]


def is_topology(T, X):
    T = set(T)
    if frozenset() not in T or frozenset(X) not in T:
        return False
    return all(a | b in T and a & b in T for a in T for b in T)   # finite set: pairwise unions suffice


def count_topologies(n):
    X = frozenset(range(n))
    middle = [s for s in powerset(X) if 0 < len(s) < n]
    return sum(is_topology(set(extra) | {frozenset(), X}, X) for extra in powerset(middle))


assert [count_topologies(n) for n in (1, 2, 3)] == [1, 4, 29]
X3 = frozenset("abc")
assert is_topology(powerset(X3), X3) and is_topology([frozenset(), X3], X3)          # discrete and trivial
assert not is_topology([frozenset(), frozenset("a"), frozenset("b"), X3], X3)        # {a} U {b} is missing
# A metric on a finite set always gives the discrete topology: a ball smaller than the smallest
# distance contains only its centre, so every single point is open.
P = rng.normal(size=(30, 2))
D = np.sqrt(sq_dists(P, P))
np.fill_diagonal(D, 0)
r = D[~np.eye(30, dtype=bool)].min() / 2
assert all(((D[i] < r).sum() == 1) for i in range(30))
print("demo 2 OK - 1, 4, 29 topologies on 1, 2, 3 points; discrete and trivial are topologies; "
      "a finite metric space is discrete")

# ------------------------------------------------------------- demo 3: same nearness, different distances
# On R^n, ||x||_inf <= ||x||_2 <= ||x||_1 <= n ||x||_inf, so every ball of one norm contains a ball of
# the other around the same centre. The open sets, and with them continuity and convergence, agree.
for n in (2, 5, 50):
    x = rng.normal(size=(10_000, n))
    linf, l2, l1 = np.abs(x).max(1), np.linalg.norm(x, axis=1), np.abs(x).sum(1)
    assert np.all(linf <= l2 + 1e-12) and np.all(l2 <= l1 + 1e-12) and np.all(l1 <= n * linf + 1e-12)
# Inside the L1 ball of radius 1 sits the L-infinity ball of radius 1/2, inside that the L2 ball of
# radius 1/2, inside that the L1 ball of radius 1/2, and so on (Fig. 2).
pts = rng.uniform(-1, 1, size=(200_000, 2))
inf_half = np.abs(pts).max(1) < 0.5
l2_half = np.linalg.norm(pts, axis=1) < 0.5
l1_half = np.abs(pts).sum(1) < 0.5
assert np.all(np.abs(pts[inf_half]).sum(1) < 1) and np.all(np.abs(pts[l2_half]).max(1) < 0.5)
assert np.all(np.linalg.norm(pts[l1_half], axis=1) < 0.5)
# A metric that changes the topology: the discrete metric (distance 1 between any two different points).
# The sequence 1/k converges to 0 for the usual distance but never gets within 1/2 for the discrete one.
seq = 1 / np.arange(1, 10_001)
usual = np.abs(seq - 0)
discrete = np.where(seq != 0, 1.0, 0.0)
assert np.all(usual[2:] < 0.5) and usual[-1] < 1e-3 and not np.any(discrete < 0.5)
print("demo 3 OK - L1, L2, L-infinity balls nest inside each other, so the three norms give the same open sets")

# Fig. 2: the nested balls.
fig, ax = plt.subplots(figsize=(5.4, 5.4), constrained_layout=True)
t = np.linspace(0, 2 * np.pi, 400)
shapes = [("L1", 1.0), ("Linf", 0.5), ("L2", 0.5), ("L1", 0.5), ("Linf", 0.25), ("L2", 0.25)]
colour = {"L1": RED, "Linf": BLUE, "L2": INK}
for kind, rad in shapes:
    if kind == "L2":
        ax.plot(rad * np.cos(t), rad * np.sin(t), color=colour[kind], lw=1.8)
    elif kind == "L1":
        ax.plot(rad * np.array([1, 0, -1, 0, 1]), rad * np.array([0, 1, 0, -1, 0]), color=colour[kind], lw=1.8)
    else:
        ax.plot(rad * np.array([1, -1, -1, 1, 1]), rad * np.array([1, 1, -1, -1, 1]), color=colour[kind], lw=1.8)
for text, colour_, tip, at in [(r"$L_1$", RED, (0.75, 0.25), (0.85, 0.75)), (r"$L_\infty$", BLUE, (0.5, -0.5), (0.8, -0.85)),
                              (r"$L_2$", INK, (-0.354, 0.354), (-0.85, 0.8))]:
    ax.annotate(text, tip, xytext=at, color=colour_, fontsize=16, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=colour_, lw=0.9))
ax.plot([0], [0], "o", color=INK, ms=4)
ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
fig.savefig(f"{OUT}/blog-math-gdl-05-nested-balls.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 4: continuity without epsilons
# f is continuous when the preimage of every open set is open. The step function fails at 0: the
# preimage of (0.5, 1.5) is [0, inf), and no interval around 0 fits inside it.
step_fn = lambda x: (x >= 0).astype(float)
pre = lambda f, lo, hi, x: (f(x) > lo) & (f(x) < hi)
for rad in 10.0 ** -np.arange(1, 12):
    assert pre(step_fn, 0.5, 1.5, np.array([0.0]))[0] and not pre(step_fn, 0.5, 1.5, np.array([-rad / 2]))[0]
# For x^2 the preimage of (1, 4) is (-2, -1) U (1, 2), open: every point in it has room on both sides.
xs = np.linspace(-3, 3, 600_001)
inside = pre(lambda x: x**2, 1, 4, xs)
assert np.allclose(xs[inside][[0, -1]], [-2, 2], atol=1e-4) and not inside[np.abs(xs).argmin()]
# A homeomorphism ignores size: h(x) = x / (1 - |x|) stretches (-1, 1) onto all of R, and
# h^-1(y) = y / (1 + |y|) undoes it. Both are continuous and increasing.
h = lambda x: x / (1 - np.abs(x))
hinv = lambda y: y / (1 + np.abs(y))
x = np.linspace(-0.999, 0.999, 2001)
y = np.linspace(-1e3, 1e3, 2001)
assert np.allclose(hinv(h(x)), x) and np.allclose(h(hinv(y)), y)
assert np.all(np.diff(h(x)) > 0) and np.all(np.diff(hinv(y)) > 0) and h(0.999) > 998
# The cube's surface and the sphere are homeomorphic by radial projection.
cube = rng.uniform(-1, 1, size=(5000, 3))
cube /= np.abs(cube).max(1, keepdims=True)               # points with ||x||_inf = 1: the cube's surface
sphere = cube / np.linalg.norm(cube, axis=1, keepdims=True)
back = sphere / np.abs(sphere).max(1, keepdims=True)
assert np.allclose(np.linalg.norm(sphere, axis=1), 1) and np.allclose(back, cube)
print("demo 4 OK - step function fails the open-set test at 0; x^2 passes; (-1,1) ~ R; cube surface ~ sphere")

# ------------------------------------------------------------- demo 5: why a circle is not a line
# Cut a loop at one point and it stays in one piece; cut a line segment at an interior point and it
# falls into two. A homeomorphism would preserve this, so a circle is not homeomorphic to any interval.
def components(n, edges, removed):
    parent = {i: i for i in range(n) if i != removed}
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i, j in edges:
        if removed not in (i, j):
            parent[root(i)] = root(j)
    return len({root(i) for i in parent})


n = 50
cycle = [(i, (i + 1) % n) for i in range(n)]
path = [(i, i + 1) for i in range(n - 1)]
assert all(components(n, cycle, k) == 1 for k in range(n))
assert all(components(n, path, k) == 2 for k in range(1, n - 1))
# The theorem behind the opening puzzle: every continuous f on a circle takes the same value at two
# opposite points. Checked on 200 random smooth functions (random Fourier series).
for _ in range(200):
    a, b = rng.normal(size=6), rng.normal(size=6)
    f = lambda t: sum(a[k] * np.cos(k * t) + b[k] * np.sin(k * t) for k in range(6))
    t0 = antipodal_zero(f)
    assert abs(f(t0) - f(t0 + np.pi)) < 1e-9
# Opposite points are not special: for any fixed shift a, g(t) = f(t) - f(t + a) averages to 0 over the
# circle, so it is positive somewhere and negative somewhere, and has a zero in between.
tt = np.linspace(0, 2 * np.pi, 4001)
for _ in range(200):
    a, b = rng.normal(size=6), rng.normal(size=6)
    f = lambda t: sum(a[k] * np.cos(k * t) + b[k] * np.sin(k * t) for k in range(6))
    shift = rng.uniform(0.1, 2 * np.pi - 0.1)
    g = f(tt) - f(tt + shift)
    assert abs(g[:-1].mean()) < 1e-9 and g.min() <= 0 <= g.max()
print("demo 5 OK - removing a point never disconnects the loop but splits the path; "
      "200 random functions on the circle each repeat a value at opposite points")

# ------------------------------------------------------------- demo 6: Euler characteristic and holes
# Simplicial complexes as lists of simplices (vertex tuples). The Euler characteristic is the
# alternating count of simplices; Betti numbers b_k count independent k-dimensional holes and come
# from ranks of boundary matrices. Euler-Poincare: chi = b0 - b1 + b2 - ...
def closure(top):
    faces = set()
    for s in top:
        for r in range(1, len(s) + 1):
            faces.update(tuple(sorted(c)) for c in combinations(s, r))
    out = {}
    for s in faces:
        out.setdefault(len(s) - 1, []).append(s)
    return {k: sorted(v) for k, v in out.items()}


def boundary(cx, k):
    rows = {s: i for i, s in enumerate(cx[k - 1])}
    B = np.zeros((len(cx[k - 1]), len(cx[k])))
    for j, s in enumerate(cx[k]):
        for i in range(len(s)):
            B[rows[s[:i] + s[i + 1:]], j] = (-1) ** i
    return B


def euler(cx):
    return sum((-1) ** k * len(v) for k, v in cx.items())


def betti(cx):
    top = max(cx)
    rank = {k: np.linalg.matrix_rank(boundary(cx, k)) for k in range(1, top + 1)}
    return [int(len(cx[k]) - rank.get(k, 0) - rank.get(k + 1, 0)) for k in range(top + 1)]


def torus(n, m):
    v = lambda i, j: (i % n) * m + (j % m)
    tri = []
    for i in range(n):
        for j in range(m):
            tri += [(v(i, j), v(i + 1, j), v(i + 1, j + 1)), (v(i, j), v(i, j + 1), v(i + 1, j + 1))]
    return closure(tri)


def annulus(n):
    tri = []
    for i in range(n):
        a, b, c, d = i, (i + 1) % n, n + i, n + (i + 1) % n
        tri += [(a, b, c), (b, c, d)]
    return closure(tri)


SHAPES = {
    "point": closure([(0,)]),
    "circle (square loop)": closure([(0, 1), (1, 2), (2, 3), (0, 3)]),
    "disk (filled triangle)": closure([(0, 1, 2)]),
    "annulus": annulus(8),
    "sphere (tetrahedron surface)": closure([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]),
    "sphere (octahedron surface)": closure([(a, b, c) for a in (0, 1) for b in (2, 3) for c in (4, 5)]),
    "solid tetrahedron": closure([(0, 1, 2, 3)]),
    "torus": torus(4, 5),
    "torus, finer": torus(9, 12),
}
CHI = {name: euler(cx) for name, cx in SHAPES.items()}
BETTI = {name: betti(cx) for name, cx in SHAPES.items()}
expected = {"point": (1, [1]), "circle (square loop)": (0, [1, 1]), "disk (filled triangle)": (1, [1, 0, 0]),
            "annulus": (0, [1, 1, 0]), "sphere (tetrahedron surface)": (2, [1, 0, 1]),
            "sphere (octahedron surface)": (2, [1, 0, 1]), "solid tetrahedron": (1, [1, 0, 0, 0]),
            "torus": (0, [1, 2, 1]), "torus, finer": (0, [1, 2, 1])}
for name, (chi, b) in expected.items():
    assert CHI[name] == chi and BETTI[name] == b, name
    assert chi == sum((-1) ** k * bk for k, bk in enumerate(b))          # Euler-Poincare
# Polyhedra: V - E + F = 2 for the cube and the icosahedron too (counts of their own faces).
assert 8 - 12 + 6 == 2 and 12 - 30 + 20 == 2
# Homotopy equivalent spaces share chi: disk and point (1 = 1), annulus and circle (0 = 0). The review's
# examples fail this test: circle 0 vs point 1, sphere 2 vs point 1. So neither pair is homotopy equivalent.
assert CHI["disk (filled triangle)"] == CHI["point"] and CHI["annulus"] == CHI["circle (square loop)"]
assert CHI["circle (square loop)"] != CHI["point"] and CHI["sphere (octahedron surface)"] != CHI["point"]
print("demo 6 OK - chi and Betti numbers: " + ", ".join(f"{k} {CHI[k]} {BETTI[k]}" for k in expected))

# Fig. 3: five shapes with their Euler characteristic.
fig = plt.figure(figsize=(13, 3.4), constrained_layout=True)
def draw2d(ax, P, cx, fill=True):
    if fill and 2 in cx:
        for tri in cx[2]:
            ax.fill(*P[list(tri)].T, color=BLUE, alpha=0.18, lw=0)
    for e in cx[1]:
        ax.plot(*P[list(e)].T, color=INK, lw=1.4)
    ax.plot(*P.T, "o", color=INK, ms=4)
    ax.set(aspect="equal", xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
panels = []
ax = fig.add_subplot(1, 5, 1); ax.plot([0], [0], "o", color=INK, ms=6); ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xticks=[], yticks=[])
[s.set_visible(False) for s in ax.spines.values()]; panels.append((ax, "point", "1 vertex", 1))
ax = fig.add_subplot(1, 5, 2); ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2)); draw2d(ax, np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]), SHAPES["circle (square loop)"])
panels.append((ax, "circle", "4 − 4", 0))
ax = fig.add_subplot(1, 5, 3); ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2)); draw2d(ax, np.array([[0, 1], [-0.95, -0.6], [0.95, -0.6]]), SHAPES["disk (filled triangle)"])
panels.append((ax, "disk", "3 − 3 + 1", 1))
ax = fig.add_subplot(1, 5, 4); ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
ang = np.arange(8) * 2 * np.pi / 8
draw2d(ax, np.vstack([np.c_[np.cos(ang), np.sin(ang)], 0.45 * np.c_[np.cos(ang), np.sin(ang)]]), SHAPES["annulus"])
panels.append((ax, "annulus", "16 − 32 + 16", 0))
ax = fig.add_subplot(1, 5, 5, projection="3d")
uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 13), np.linspace(0, 2 * np.pi, 10))
ax.plot_wireframe((1 + 0.4 * np.cos(vv)) * np.cos(uu), (1 + 0.4 * np.cos(vv)) * np.sin(uu), 0.4 * np.sin(vv),
                  color=INK, lw=0.7)
ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), zlim=(-0.9, 0.9), box_aspect=(1, 1, 0.55))
ax.view_init(35, 30); ax.set_axis_off()
panels.append((ax, "torus", "108 − 216 + 108", 0))
for ax, name, count, chi in panels:
    ax.set_title(f"{name}\n{count} = {chi}", fontsize=13)
fig.savefig(f"{OUT}/blog-math-gdl-05-euler.png", dpi=150)
plt.close(fig)
assert (len(SHAPES["torus, finer"][0]), len(SHAPES["torus, finer"][1]), len(SHAPES["torus, finer"][2])) == (108, 324, 216)
assert len(SHAPES["torus"][0]) == 20
assert 12 * 9 - 2 * 12 * 9 + 12 * 9 == 0              # the drawn quad mesh: 108 vertices, 216 edges, 108 squares
assert tuple(len(SHAPES["annulus"][k]) for k in range(3)) == (16, 32, 16)

# ------------------------------------------------------------- demo 7: the manifold hypothesis
# TwoNN (Facco et al. 2017): for each point, mu = (distance to 2nd neighbour) / (distance to 1st).
# On a d-dimensional manifold mu follows a Pareto law with exponent d, so d is estimated by
# n / sum(log mu) (maximum likelihood). It needs random samples, not an evenly spaced grid.
def two_nn(A):
    d2 = sq_dists(A, A)
    np.fill_diagonal(d2, np.inf)
    d2.sort(1)
    mu = np.sqrt(d2[:, 1] / d2[:, 0])
    return len(mu) / np.sum(np.log(mu))


rng7 = np.random.default_rng(7)                       # its own generator, so earlier demos cannot shift these numbers
loop = np.array([letter_f(t).ravel() for t in rng7.uniform(0, 2 * np.pi, 400)])
turn_and_size = np.array([letter_f(t, s).ravel() for t, s in zip(rng7.uniform(0, 2 * np.pi, 800), rng7.uniform(0.7, 1.2, 800))])
noise = rng7.uniform(0, 1, size=(400, N * N))
ID = {"loop": two_nn(loop), "turn and size": two_nn(turn_and_size), "noise": two_nn(noise)}
assert 0.85 < ID["loop"] < 1.2 and 1.6 < ID["turn and size"] < 2.3 and ID["noise"] > 100
# A little pixel noise makes the same loop look high-dimensional at small scales.
noisy = loop + 0.05 * rng7.normal(size=loop.shape)
ID["loop + noise"] = two_nn(noisy)
assert ID["loop + noise"] > 10
assert [round(ID[k], 2) for k in ("loop", "turn and size")] == [0.97, 1.92]       # the values quoted in the post
assert round(ID["noise"]) == 178 and round(ID["loop + noise"], 1) == 58.7
# Straight lines in pixel space leave the loop: the midpoint of F at 0 and 90 degrees is a double
# exposure. Every rotated F is at least 0.49 times the endpoint distance away from it, about as far as
# the endpoints themselves (0.5), and the F at 45 degrees is farther still (0.56).
a, b = letter_f(0).ravel(), letter_f(np.pi / 2).ravel()
mid = (a + b) / 2
gap = np.sqrt(sq_dists(mid[None], IMAGES)).min()
assert gap > 0.49 * np.linalg.norm(a - b)
assert round(np.linalg.norm(mid - letter_f(np.pi / 4).ravel()) / np.linalg.norm(a - b), 2) == 0.56
GAP_RATIO = gap / np.linalg.norm(a - b)
print(f"demo 7 OK - TwoNN: loop {ID['loop']:.2f}, turn and size {ID['turn and size']:.2f}, "
      f"noise {ID['noise']:.0f}, loop + noise {ID['loop + noise']:.1f}; pixel midpoint is "
      f"{GAP_RATIO:.2f} x the endpoint distance from every rotated F")

# Fig. 4: linear dimension against intrinsic dimension, and a straight line that leaves the loop.
fig = plt.figure(figsize=(12, 4.4), constrained_layout=True)
gs = fig.add_gridspec(2, 4, width_ratios=[2.2, 1, 1, 1])
ax = fig.add_subplot(gs[:, 0])
ax.plot(np.arange(1, 41), np.cumsum(var)[:40], "o-", color=INK, ms=4, lw=1.5)
for q, k in zip((0.9, 0.99), (need[0], need[2])):
    ax.plot([k, k], [0, q], color=RED, lw=1, ls="--")
    ax.annotate(f"{k} components\nfor {int(q * 100)}%", (k, q), xytext=(k + 1.5, q - (0.33 if q < 0.95 else 0.2)), color=RED, fontsize=12)
ax.set(xlabel="principal components kept", ylabel="share of variance explained", ylim=(0.2, 1.02), xlim=(0, 41))
ax.set_title(f"Flat dimension: 16.  Intrinsic dimension: {ID['loop']:.1f}", loc="left", fontsize=13)
for col, (img, title) in enumerate([(a, "F at 0°"), (mid, "pixel midpoint"), (letter_f(np.pi / 4).ravel(), "F at 45°")]):
    axi = fig.add_subplot(gs[:, col + 1])
    axi.imshow(1 - img.reshape(N, N), cmap="gray", vmin=0, vmax=1)
    axi.set(xticks=[], yticks=[])
    axi.set_title(title, fontsize=13, color=RED if col == 1 else INK)
fig.savefig(f"{OUT}/blog-math-gdl-05-manifold.png", dpi=150)
plt.close(fig)
print("all demos OK")

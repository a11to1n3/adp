"""Run the Math for GDL Part 3 demos end to end and save the post's figures.

Mirrors blog/math-gdl-03-spaces.ipynb. Run from the repo root:
    python3 scripts/run_math_gdl_03_demos.py
"""
from itertools import permutations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14})
rng = np.random.default_rng(3)
OUT = "assets/images"
BLUE, RED, GREY = "#1d4ed8", "#b91c1c", "#6b7280"


def glyph(ch, n=32, size=0.75, up=8):
    """Render one character as an n x n grayscale image (1 = ink), drawn at 8x and averaged down."""
    fig = plt.figure(figsize=(1, 1), dpi=n * up)
    fig.text(0.5, 0.5, ch, ha="center", va="center_baseline", fontsize=72 * size, family="DejaVu Sans")
    fig.canvas.draw()
    img = 1 - np.asarray(fig.canvas.buffer_rgba())[..., 0].astype(float) / 255
    plt.close(fig)
    return img.reshape(n, up, n, up).mean(axis=(1, 3))


# ------------------------------------------------------------- demo 1: the opening puzzle
F = glyph("F")
F_moved = np.roll(F, 3, axis=1)                        # the same F, three pixels to the right
others = {ch: glyph(ch) for ch in "EPL"}
others["blank"] = np.zeros_like(F)
dist = lambda a, b: np.linalg.norm(a - b)              # Euclidean distance on 32 x 32 = 1024 numbers
d_moved = dist(F, F_moved)
d_others = {k: dist(F, v) for k, v in others.items()}
assert all(d < d_moved for d in d_others.values())     # every other image is closer than the moved F
assert d_others["E"] < d_others["P"] < d_others["L"] < d_others["blank"]          # the order in Fig. 1
assert np.allclose([d_others[k] for k in ["E", "P", "L", "blank"]] + [d_moved],
                   [4.98, 5.29, 6.12, 7.55, 8.32], atol=0.005)
# Pixel distance ignores where pixels are: shuffle all pixels the same way and no distance changes.
shuffle = rng.permutation(32 * 32)
assert np.isclose(dist(F.ravel()[shuffle], F_moved.ravel()[shuffle]), d_moved)
print(f"demo 1 OK - moved F is {d_moved:.2f} from F; " +
      ", ".join(f"{k} {v:.2f}" for k, v in d_others.items()))

panels = [("F", F, None)] + [(k, v, d_others[k]) for k, v in sorted(others.items(), key=lambda kv: d_others[kv[0]])]
panels.append(("F, moved 3 px", F_moved, d_moved))
fig, axes = plt.subplots(1, len(panels), figsize=(13, 3.4), constrained_layout=True)
for ax, (name, img, d) in zip(axes, panels):
    ax.imshow(img, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(RED if name.startswith("F,") else GREY)
        s.set_linewidth(2.5 if name.startswith("F,") else 1)
    ax.set_title("original" if d is None else name, fontsize=19)
    ax.set_xlabel("" if d is None else f"{d:.2f}", fontsize=21,
                  color=RED if name.startswith("F,") else "black")
fig.savefig(f"{OUT}/blog-math-gdl-03-pixel-distance.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 2: vector spaces
def vector_space_axioms(add, scale, zero, neg, sample, close, trials=200):
    """Spot-check the eight vector-space axioms on random vectors and scalars."""
    for _ in range(trials):
        u, v, w = sample(), sample(), sample()
        a, b = rng.normal(size=2)
        assert close(add(u, add(v, w)), add(add(u, v), w))           # + is associative
        assert close(add(u, v), add(v, u))                           # + is commutative
        assert close(add(u, zero), u)                                # zero vector
        assert close(add(v, neg(v)), zero)                           # additive inverse
        assert close(scale(a, add(u, v)), add(scale(a, u), scale(a, v)))
        assert close(scale(a + b, v), add(scale(a, v), scale(b, v)))
        assert close(scale(a, scale(b, v)), scale(a * b, v))
        assert close(scale(1.0, u), u)
    return True


# R^4: temperature readings at the four stations (aachen, berlin, cologne, dresden).
assert vector_space_axioms(lambda u, v: u + v, lambda a, u: a * u, np.zeros(4), lambda u: -u,
                           lambda: rng.normal(size=4), np.allclose)
# Functions on [0, 1]: add and scale pointwise. We compare functions on 101 test points.
xs = np.linspace(0, 1, 101)
fn_close = lambda f, g: np.allclose(f(xs), g(xs))
random_fn = lambda: (lambda c: (lambda x: c[0] * np.sin(c[1] * x) + c[2] * x ** 2))(rng.normal(size=3))
assert vector_space_axioms(lambda f, g: (lambda x: f(x) + g(x)), lambda a, f: (lambda x: a * f(x)),
                           lambda x: 0 * x, lambda f: (lambda x: -f(x)), random_fn, fn_close)
# A space whose "vectors" are positive numbers: "adding" is multiplying, "scaling" is a power.
# Its zero vector is the number 1, and the inverse of x is 1/x.
pos = lambda: np.exp(rng.normal())
assert vector_space_axioms(lambda u, v: u * v, lambda a, u: u ** a, 1.0, lambda u: 1 / u, pos, np.isclose)
# Consequences of the axioms (Proposition 1): 0 . v is the zero vector and (-1) . v is -v.
x = pos()
assert np.isclose(x ** 0.0, 1.0) and np.isclose(x ** -1.0, 1 / x)

# Non-examples.
p, q = np.array([0.7, 0.2, 0.1, 0.0]), np.array([0.1, 0.1, 0.4, 0.4])   # probability vectors
assert np.isclose((p + q).sum(), 2.0)                  # their sum is not a probability vector
u = np.array([1.0, 0.0])
assert np.isclose(np.linalg.norm(u + u), 2.0)          # unit vectors are not closed under +
S = np.eye(3) + np.eye(3)                              # the sum of two rotation matrices (here two identities)
assert not np.allclose(S.T @ S, np.eye(3))             # is not a rotation: rotations are not closed under +

# Coordinates depend on a basis; the vector does not.
t = np.array([18.0, 12.0, 15.0, 9.0])                  # one day's readings, as in the Part 2 notebook
B = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], float).T / 2   # columns: a new basis
coords = np.linalg.solve(B, t)                         # coordinates of t in that basis
assert np.allclose(B @ coords, t) and np.allclose(coords, [27, 6, 3, 0])
print(f"demo 2 OK - R^4, functions, and (positive numbers, x, ^) pass the axioms; t has coordinates {coords} in basis B")

# ------------------------------------------------------------- demo 3: tensors and einsum
T = np.arange(1, 13).reshape(3, 2, 2)                  # the review's 3 x 2 x 2 example
v = np.array([1.0, 10.0])
M = np.einsum("ijk,j->ik", T, v)                       # T_ijk v^j = M_ik: sum over the repeated j
assert np.allclose(M, [[31, 42], [75, 86], [119, 130]])
M_loops = np.array([[sum(T[i, j, k] * v[j] for j in range(2)) for k in range(2)] for i in range(3)])
assert M.shape == (3, 2) and np.allclose(M, M_loops)
a, b = rng.normal(size=5), rng.normal(size=5)
assert np.isclose(np.einsum("i,i->", a, b), a @ b)     # u_i v^i is the dot product
A = rng.normal(size=(4, 5))
assert np.allclose(np.einsum("ij,j->i", A, b), A @ b)  # M_ij v^j is matrix times vector

# A batch of images [B, C, H, W] is a vector in a space of dimension B*C*H*W.
X, Y = rng.normal(size=(8, 3, 32, 32)), rng.normal(size=(8, 3, 32, 32))
assert np.allclose(2 * X + Y, (2 * X.ravel() + Y.ravel()).reshape(X.shape))
# A 1 x 1 convolution mixes channels at every pixel: one contraction over the channel index c.
W1 = rng.normal(size=(16, 3))
out = np.einsum("oc,bchw->bohw", W1, X)
assert out.shape == (8, 16, 32, 32)
assert np.allclose(out[2, :, 5, 7], W1 @ X[2, :, 5, 7])
print(f"demo 3 OK - T_ijk v^j = {M.tolist()}; a 1x1 conv is einsum('oc,bchw->bohw')")

# ------------------------------------------------------------- demo 4: norms
def lp(u, p):
    u = np.abs(np.asarray(u, float))
    return u.max() if p == np.inf else (u ** p).sum() ** (1 / p)


for p in [1, 2, 3, np.inf]:
    for _ in range(500):
        u, w = rng.normal(size=4), rng.normal(size=4)
        c = rng.normal()
        assert np.isclose(lp(c * u, p), abs(c) * lp(u, p))                 # homogeneity
        assert lp(u + w, p) <= lp(u, p) + lp(w, p) + 1e-12                 # triangle inequality
    assert lp(np.zeros(4), p) == 0

# For p < 1 the formula is not a norm: the triangle inequality fails.
e1, e2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
assert np.isclose(lp(e1 + e2, 0.5), 4.0) and lp(e1, 0.5) + lp(e2, 0.5) == 2.0

anomaly = t - t.mean()                                 # readings minus the day's mean
norms = {p: lp(anomaly, p) for p in [1, 2, np.inf]}
assert norms[np.inf] <= norms[2] <= norms[1]           # always true on R^n
assert np.isclose(norms[1], 12.0) and np.isclose(norms[np.inf], 4.5) and np.isclose(norms[2], np.sqrt(45))


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


# Rotations keep L2 lengths; they change L1 and L-infinity lengths.
R30 = rot(np.pi / 6)
for _ in range(200):
    u = rng.normal(size=2)
    assert np.isclose(lp(R30 @ u, 2), lp(u, 2))
assert np.isclose(lp(rot(np.pi / 4) @ e1, 1), np.sqrt(2))                # (1, 0) has L1 length sqrt(2) after 45 degrees
# Among rotations, only multiples of 90 degrees keep every L1 length.
angles = np.arange(0, 360)
keeps_l1 = [a for a in angles if all(np.isclose(lp(rot(np.deg2rad(a)) @ u, 1), lp(u, 1))
                                     for u in rng.normal(size=(20, 2)))]
assert keeps_l1 == [0, 90, 180, 270]
# The 8 signed permutation matrices (4 rotations, 4 reflections) are the linear maps keeping the diamond.
signed_perms = [np.diag(s) @ P for P in (np.eye(2), np.eye(2)[::-1]) for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)]]
assert len(signed_perms) == 8
for Mx in signed_perms:
    assert all(np.isclose(lp(Mx @ u, 1), lp(u, 1)) for u in rng.normal(size=(50, 2)))
assert sum(np.isclose(np.linalg.det(Mx), 1) for Mx in signed_perms) == 4      # 4 rotations, 4 reflections
# Permutations keep every Lp length: relabelling stations never changes a norm.
for perm in permutations(range(4)):
    assert all(np.isclose(lp(anomaly[list(perm)], p), norms[p]) for p in norms)

# Norms of functions: the sum becomes an integral. ||sin||_2 on [0, 2 pi] is sqrt(pi).
grid = np.linspace(0, 2 * np.pi, 200_001)
l2_sin = np.sqrt(np.trapezoid(np.sin(grid) ** 2, grid))
assert np.isclose(l2_sin, np.sqrt(np.pi))
print(f"demo 4 OK - L1, L2, L3, Linf pass the norm axioms; L0.5 fails; anomaly norms {norms}; "
      f"L1 kept only by rotations {keeps_l1}")

# Fig. 3: unit balls of L1, L2, Linf, and their images under a 30-degree rotation.
fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
phi = np.linspace(0, 2 * np.pi, 721)
for ax, (p, name) in zip(axes, [(1, "$L_1$"), (2, "$L_2$"), (np.inf, r"$L_\infty$")]):
    circ = np.stack([np.cos(phi), np.sin(phi)])
    ball = circ / np.array([lp(c, p) for c in circ.T])  # rescale each direction to length 1 in this norm
    turned = R30 @ ball
    ax.fill(*ball, color=BLUE, alpha=0.12)
    ax.plot(*ball, color=BLUE, lw=2.6, label="unit ball")
    ax.plot(*turned, color=RED, lw=2.0, ls="--", label="rotated by 30°")
    ax.set_aspect("equal"); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_title(name + (": rotation keeps it" if p == 2 else ": rotation moves it"))
axes[0].legend(loc="lower left", fontsize=11, frameon=False)
fig.savefig(f"{OUT}/blog-math-gdl-03-unit-balls.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 5: metrics
def check_metric(d, sample, trials=500, pseudo=False):
    for _ in range(trials):
        x, y, z = sample(), sample(), sample()
        assert d(x, y) >= 0 and np.isclose(d(x, y), d(y, x))
        assert d(x, z) <= d(x, y) + d(y, z) + 1e-9
        assert np.isclose(d(x, x), 0)
        if not pseudo:
            assert d(x, y) > 0                         # distinct random points are at positive distance
    return True


# A norm induces a metric (Proposition 2).
for p in [1, 2, np.inf]:
    assert check_metric(lambda u, v: lp(u - v, p), lambda: rng.normal(size=4))

# A metric that comes from no norm: d(u, v) = sum_i sqrt|u_i - v_i|.
d_sqrt = lambda u, v: np.sqrt(np.abs(u - v)).sum()
assert check_metric(d_sqrt, lambda: rng.normal(size=4))
u, w = rng.normal(size=4), rng.normal(size=4)
assert np.isclose(d_sqrt(2 * u, 2 * w), np.sqrt(2) * d_sqrt(u, w))      # scaling by 2 multiplies it by sqrt 2, not 2

# A metric on a set with no vector space structure: distance along the Earth between stations.
coords_deg = {"aachen": (50.776, 6.084), "berlin": (52.520, 13.405),
              "cologne": (50.938, 6.960), "dresden": (51.051, 13.738)}


def great_circle_km(a, b):
    (la1, lo1), (la2, lo2) = np.deg2rad(coords_deg[a]), np.deg2rad(coords_deg[b])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


names = sorted(coords_deg)
for a in names:
    for b in names:
        assert np.isclose(great_circle_km(a, b), great_circle_km(b, a))
        for c in names:
            assert great_circle_km(a, c) <= great_circle_km(a, b) + great_circle_km(b, c) + 1e-9
km = {(a, b): great_circle_km(a, b) for a in names for b in names if a < b}
assert round(km[("aachen", "cologne")]) == 64 and round(km[("aachen", "dresden")]) == 537

# Squared Euclidean distance breaks the triangle inequality but satisfies it with C = 2.
sq = lambda u, v: lp(u - v, 2) ** 2
a0, a1, a2 = np.array([0.0]), np.array([1.0]), np.array([2.0])
assert sq(a0, a2) == 4.0 > sq(a0, a1) + sq(a1, a2) == 2.0
for _ in range(500):
    x, y, z = rng.normal(size=(3, 4))
    assert sq(x, z) <= 2 * (sq(x, y) + sq(y, z)) + 1e-9

# The puzzle, resolved: compare images up to shifts. d_G(x, y) = min over all 2D cyclic shifts of ||x - shift(y)||.
shifts = [(i, j) for i in range(32) for j in range(32)]
d_shift = lambda x, y: min(dist(x, np.roll(y, s, axis=(0, 1))) for s in shifts)
assert np.isclose(d_shift(F, F_moved), 0)              # a moved F is at distance 0: a pseudo-metric
assert np.isclose(d_shift(F, others["E"]), 4.69, atol=0.005)   # the E is still a different letter
small = lambda: rng.normal(size=(32, 32)) * (rng.random((32, 32)) < 0.05)
for _ in range(20):                                    # symmetry and the triangle inequality survive
    x, y, z = small(), small(), small()
    assert np.isclose(d_shift(x, y), d_shift(y, x))
    assert d_shift(x, z) <= d_shift(x, y) + d_shift(y, z) + 1e-9
d_shift_E = d_shift(F, others["E"])

# Hausdorff and Chamfer distances between point clouds.
def hausdorff(A, B):
    D = np.linalg.norm(A[:, None] - B[None], axis=-1)
    return max(D.min(axis=1).max(), D.min(axis=0).max())


def chamfer(A, B):
    D = np.linalg.norm(A[:, None] - B[None], axis=-1)
    return D.min(axis=1).mean() + D.min(axis=0).mean()


cloud = rng.normal(size=(50, 3))
assert np.isclose(hausdorff(cloud, cloud[rng.permutation(50)]), 0)      # order of points is irrelevant
for _ in range(100):
    A, B, C = rng.normal(size=(20, 3)), rng.normal(size=(25, 3)), rng.normal(size=(15, 3))
    assert np.isclose(hausdorff(A, B), hausdorff(B, A))
    assert hausdorff(A, C) <= hausdorff(A, B) + hausdorff(B, C) + 1e-9
noisy = cloud + 0.01 * rng.normal(size=cloud.shape)
outlier = np.vstack([noisy, [[10.0, 0.0, 0.0]]])       # one stray point
h_noisy, h_out = hausdorff(cloud, noisy), hausdorff(cloud, outlier)
c_noisy, c_out = chamfer(cloud, noisy), chamfer(cloud, outlier)
assert h_out / h_noisy > 100 and c_out / c_noisy < 10 # one stray point dominates Hausdorff, barely moves Chamfer
assert round(h_noisy, 2) == round(c_noisy, 2) == 0.03 and round(h_out) == 8 and round(c_out, 2) == 0.19
print(f"demo 5 OK - norm metrics, sqrt metric, great-circle km {km[('aachen', 'cologne')]:.0f}/"
      f"{km[('aachen', 'dresden')]:.0f}; shift distance F-to-moved-F 0, F-to-E {d_shift_E:.2f}; "
      f"Hausdorff {h_noisy:.3f} -> {h_out:.2f} with one outlier, Chamfer {c_noisy:.3f} -> {c_out:.3f}")

# ------------------------------------------------------------- demo 6: inner products
def check_inner(ip, sample, trials=300):
    for _ in range(trials):
        u, v, w = sample(), sample(), sample()
        a = rng.normal()
        assert np.isclose(ip(u, v), ip(v, u))                               # symmetry
        assert np.isclose(ip(a * u + w, v), a * ip(u, v) + ip(w, v))        # linearity
        assert ip(u, u) > 0                                                 # positive definiteness
        assert abs(ip(u, v)) <= np.sqrt(ip(u, u) * ip(v, v)) + 1e-9         # Cauchy-Schwarz
    return True


assert check_inner(lambda u, v: u @ v, lambda: rng.normal(size=4))
frob = lambda A, B: np.trace(A @ B.T)
assert check_inner(frob, lambda: rng.normal(size=(3, 3)))
A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
assert np.isclose(frob(A, B), (A * B).sum())           # trace(A B^T) is the dot product of the entries

# Functions: <f, g> = integral of f g. sin and cos are orthogonal on [0, 2 pi].
ip_fn = lambda f, g: np.trapezoid(f(grid) * g(grid), grid)
assert abs(ip_fn(np.sin, np.cos)) < 1e-9
assert np.isclose(ip_fn(np.sin, np.sin), np.pi)

# Pearson correlation is the cosine of the angle between centered vectors.
t2 = np.array([16.0, 13.0, 14.0, 12.0])               # a second day at the same stations
cosine = lambda u, v: (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
r = cosine(t - t.mean(), t2 - t2.mean())
assert np.isclose(r, np.corrcoef(t, t2)[0, 1])
assert 10 < np.degrees(np.arccos(r)) < 11              # the two days' anomalies are about 10.7 degrees apart

# The parallelogram law holds for L2 and fails for L1 and L-infinity.
para = lambda u, v, p: 2 * lp(u, p) ** 2 + 2 * lp(v, p) ** 2 - lp(u + v, p) ** 2 - lp(u - v, p) ** 2
for _ in range(200):
    u, v = rng.normal(size=(2, 4))
    assert abs(para(u, v, 2)) < 1e-9
assert np.isclose(para(e1, e2, 1), -4.0) and np.isclose(para(e1, e2, np.inf), 2.0)

# Polarization recovers the dot product from the L2 norm, but turns L1 into something that is not linear.
polar = lambda u, v, p: (lp(u + v, p) ** 2 - lp(u - v, p) ** 2) / 4
for _ in range(200):
    u, v = rng.normal(size=(2, 4))
    assert np.isclose(polar(u, v, 2), u @ v)
w = np.array([0.0, 1.0])
assert not np.isclose(polar(e1 + w, e1, 1), polar(e1, e1, 1) + polar(w, e1, 1))

# Pythagoras for pairwise orthogonal vectors (Theorem 1).
Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
vs = Q.T[:4] * rng.uniform(0.5, 3, size=(4, 1))        # four orthogonal vectors of random lengths
assert np.isclose(np.linalg.norm(vs.sum(0)) ** 2, (np.linalg.norm(vs, axis=1) ** 2).sum())
# Without orthogonality the inequality can go either way (the review says it is always <=).
v1 = np.array([1.0, 2.0])
assert np.linalg.norm(v1 + v1) ** 2 > 2 * np.linalg.norm(v1) ** 2    # 20 > 10
assert np.linalg.norm(v1 - v1) ** 2 < 2 * np.linalg.norm(v1) ** 2    # 0 < 10

# The gradient depends on the inner product (a preview of Part 4). For <u, v>_A = u^T A v, the gradient g_A
# is defined by <g_A, v>_A = (directional derivative of f along v) for every v, which gives g_A = A^{-1} grad f.
A_ip = np.array([[2.0, 1.0], [1.0, 3.0]])                # symmetric positive definite, so an inner product
f_quad = lambda x: x[0] ** 2 + 3 * x[0] * x[1]
x0 = np.array([1.0, 2.0])
grad_euclid = np.array([2 * x0[0] + 3 * x0[1], 3 * x0[0]])
grad_A = np.linalg.solve(A_ip, grad_euclid)
for vdir in rng.normal(size=(20, 2)):
    deriv = (f_quad(x0 + 1e-6 * vdir) - f_quad(x0 - 1e-6 * vdir)) / 2e-6
    assert np.isclose(grad_euclid @ vdir, deriv, atol=1e-5) and np.isclose(grad_A @ A_ip @ vdir, deriv, atol=1e-5)
assert not np.allclose(grad_A / np.linalg.norm(grad_A), grad_euclid / np.linalg.norm(grad_euclid))

# Rotations and reflections are exactly the linear maps that keep inner products: Q^T Q = I.
for _ in range(50):
    u, v = rng.normal(size=(2, 5))
    assert np.isclose((Q @ u) @ (Q @ v), u @ v)
print(f"demo 6 OK - dot, Frobenius, and L2 inner products pass; correlation of the two days = {r:.3f}; "
      f"parallelogram law fails for L1 ({para(e1, e2, 1):.0f}) and Linf ({para(e1, e2, np.inf):.0f})")

# ------------------------------------------------------------- demo 7: high dimensions
dims = [3, 30, 300, 3000]
cosines = {}
for d in dims:
    U, V = rng.normal(size=(2, 20000, d))
    cosines[d] = (U * V).sum(1) / np.linalg.norm(U, axis=1) / np.linalg.norm(V, axis=1)
    assert abs(cosines[d].std() * np.sqrt(d) - 1) < 0.03                    # spread shrinks like 1/sqrt(d)
assert (np.abs(cosines[3000]) < 0.1).mean() > 0.999

# 10,000 random directions in 1,000 dimensions: all ~50 million pairs are between 78 and 102 degrees
# apart, and more than 99% are within 5 degrees of a right angle.
Xd = rng.normal(size=(10_000, 1000))
Xd /= np.linalg.norm(Xd, axis=1, keepdims=True)
G = np.abs(Xd @ Xd.T)
np.fill_diagonal(G, 0)
worst = np.degrees(np.arccos(G.max()))
n_pairs = 10_000 * 9_999 // 2
within5 = 1 - ((G > np.cos(np.deg2rad(85))).sum() // 2) / n_pairs
assert worst > 78 and within5 > 0.99
del G, Xd

# Attention: for random q, k with unit-variance entries, q . k has variance d; dividing by sqrt(d) brings it back to 1.
att_dims = [4, 16, 64, 256, 1024]
top_raw, top_scaled = [], []
for d in att_dims:
    q, K = rng.normal(size=(4000, d)), rng.normal(size=(4000, 10, d))
    s = np.einsum("nd,nkd->nk", q, K)
    assert abs(s.var() / d - 1) < 0.1 and abs((s / np.sqrt(d)).var() - 1) < 0.1
    for store, sc in [(top_raw, s), (top_scaled, s / np.sqrt(d))]:
        e = np.exp(sc - sc.max(1, keepdims=True))
        store.append((e / e.sum(1, keepdims=True)).max(1).mean())
assert top_raw[-1] > 0.95 and all(0.25 < x < 0.4 for x in top_scaled)
print(f"demo 7 OK - cos spread * sqrt(d) ~ 1; worst pair among 10k directions in 1000-D: {worst:.1f} deg, "
      f"{100 * within5:.1f}% within 5 deg of 90; "
      f"top attention weight raw {np.round(top_raw, 2)}, scaled {np.round(top_scaled, 2)}")

# Fig. 4: angles between random vectors, and what the 1/sqrt(d) in attention does.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
bins = np.linspace(0, 180, 91)
shades = ["#bfdbfe", "#60a5fa", "#2563eb", "#1e3a8a"]
for d, col in zip(dims, shades):
    axes[0].hist(np.degrees(np.arccos(np.clip(cosines[d], -1, 1))), bins=bins, density=True,
                 histtype="stepfilled", alpha=0.75, color=col, label=f"d = {d:,}")
axes[0].set_xlim(0, 180); axes[0].set_xticks([0, 45, 90, 135, 180])
axes[0].set_xlabel("angle between two random vectors (degrees)"); axes[0].set_yticks([])
axes[0].legend(frameon=False, fontsize=11, loc="upper left")
axes[0].set_title("Random directions are nearly orthogonal")
axes[1].plot(att_dims, top_raw, "o-", color=RED, lw=2.2, label=r"raw scores $q\cdot k$")
axes[1].plot(att_dims, top_scaled, "o-", color=BLUE, lw=2.6, label=r"scaled $q\cdot k/\sqrt{d}$")
axes[1].axhline(0.1, color=GREY, ls=":", lw=1.2)
axes[1].text(5, 0.12, "uniform over 10 keys", color=GREY, fontsize=11)
axes[1].set_xscale("log"); axes[1].set_ylim(0, 1.02)
axes[1].set_xticks(att_dims, [str(d) for d in att_dims]); axes[1].minorticks_off()
axes[1].set_xlabel("dimension d of queries and keys"); axes[1].set_ylabel("largest attention weight")
axes[1].legend(frameon=False, fontsize=11, loc="center right")
axes[1].set_title("Softmax over 10 random keys")
fig.savefig(f"{OUT}/blog-math-gdl-03-high-dimensions.png", dpi=150)
plt.close(fig)
print("all demos OK")

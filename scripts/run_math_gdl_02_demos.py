"""Run the Math for GDL Part 2 demos end to end and save the post's figures.

Mirrors blog/math-gdl-02-groups.ipynb. Run from the repo root:
    python3 scripts/run_math_gdl_02_demos.py
"""
from itertools import permutations, product

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14})
rng = np.random.default_rng(11)
OUT = "assets/images"


def check_group(G, op, e):
    """Brute-force the group axioms on a finite set G with operation op and identity e."""
    closed = all(op(a, b) in G for a in G for b in G)
    assoc = all(op(op(a, b), c) == op(a, op(b, c)) for a in G for b in G for c in G)
    ident = all(op(e, a) == a == op(a, e) for a in G)
    inverses = all(any(op(a, b) == e == op(b, a) for b in G) for a in G)
    return closed and assoc and ident and inverses


# ------------------------------------------------------------------ demo 1: groups
C4 = [0, 90, 180, 270]                                 # rotations of a square, in degrees
rot = lambda a, b: (a + b) % 360                       # combine two rotations
assert check_group(C4, rot, 0)
assert all(rot(a, b) == rot(b, a) for a in C4 for b in C4)          # C4 is abelian

S3 = list(permutations(range(3)))                      # all 6 orderings of 3 items
compose = lambda p, q: tuple(p[q[i]] for i in range(3))             # first q, then p
assert check_group(S3, compose, (0, 1, 2))
swap01, swap12 = (1, 0, 2), (0, 2, 1)                  # swap the first two / the last two items
assert compose(swap12, swap01) != compose(swap01, swap12)          # S3 is not abelian

assert check_group([0, 180], rot, 0)                   # C2 = {0, 180} is a subgroup of C4
assert (5 - 3) - 1 != 5 - (3 - 1)                      # subtraction is not associative
print("demo 1 OK - C4 and S3 are groups; C4 is abelian, S3 is not; C2 <= C4")

# 3D rotations do NOT commute: turn about x then y, versus y then x.
def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


q = np.pi / 2
assert not np.allclose(Rx(q) @ Ry(q), Ry(q) @ Rx(q))
print("demo 1 OK - rotations of 3D space form a NON-abelian group")

# ------------------------------------------------------------- demo 2: homomorphisms
phi = {0: 0, 90: 1, 180: 2, 270: 3}                    # C4 -> Z4
add4 = lambda a, b: (a + b) % 4
assert all(phi[rot(a, b)] == add4(phi[a], phi[b]) for a in C4 for b in C4)
assert len(set(phi.values())) == 4                     # bijective, so C4 and Z4 are isomorphic

psi = {0: 0, 90: 180, 180: 0, 270: 180}                # C4 -> C2
assert all(psi[rot(a, b)] == rot(psi[a], psi[b]) for a in C4 for b in C4)
assert len(set(psi.values())) < 4                      # a homomorphism, but not injective
# Proposition 2: identity to identity, inverses to inverses (inverse of a in C4 is -a mod 360).
assert phi[0] == 0 and psi[0] == 0
assert all(phi[(-a) % 360] == (-phi[a]) % 4 for a in C4)
assert all(psi[(-a) % 360] == (-psi[a]) % 360 for a in C4)
print("demo 2 OK - phi: C4 -> Z4 is an isomorphism; psi: C4 -> C2 a non-injective homomorphism")

# A representation: a homomorphism from C4 into invertible 2x2 matrices (combining = multiplying).
def R2(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


assert all(np.allclose(R2(rot(a, b)), R2(a) @ R2(b)) for a in C4 for b in C4)
print("demo 2 OK - 90k degrees -> 2x2 rotation matrix is a homomorphism (a representation of C4)")

# ------------------------------------------------------------------ demo 3: actions
# C4 acting on the corners A, B, C, D of a square (listed counter-clockwise).
corners = "ABCD"
act_C4 = lambda g, v: corners[(corners.index(v) + g // 90) % 4]
for v in corners:
    assert act_C4(0, v) == v                                            # identity
    for g, a in product(C4, C4):
        assert act_C4(rot(g, a), v) == act_C4(g, act_C4(a, v))         # compatibility
assert act_C4(90, "A") == "B" and act_C4(180, "A") == "C"
# psi from demo 2 records whether a rotation swaps the two diagonals {A, C} and {B, D}.
assert all((psi[g] == 180) == (act_C4(g, "A") in "BD") for g in C4)

# S3 acting on functions f: {0,1,2} -> R. The inverse in (g.f)(x) = f(g^-1 . x) matters.
inv = lambda p: tuple(int(i) for i in np.argsort(p))
apply = lambda p, x: p[x]
act_fn = lambda g, f: tuple(f[apply(inv(g), x)] for x in range(3))         # correct
act_bad = lambda g, f: tuple(f[apply(g, x)] for x in range(3))             # no inverse
f = (1.0, 5.0, 2.0)
assert all(act_fn(compose(g, a), f) == act_fn(g, act_fn(a, f)) for g in S3 for a in S3)
broken = sum(act_bad(compose(g, a), f) != act_bad(g, act_bad(a, f)) for g in S3 for a in S3)
non_commuting = sum(compose(g, a) != compose(a, g) for g in S3 for a in S3)
assert broken == non_commuting == 18                   # it fails exactly where the order matters
# Without the inverse, acting with a then g gives (a o g).f: the order reverses.
assert all(act_bad(g, act_bad(a, f)) == act_bad(compose(a, g), f) for g in S3 for a in S3)
print(f"demo 3 OK - (g.f)(x) = f(g^-1 x) is an action; without the inverse, {broken} of 36 pairs break it")

# ------------------------------------------------------------------- demo 4: orbits
orbit_A = {act_C4(g, "A") for g in C4}
assert orbit_A == set(corners)
temps = np.array([18.0, 12.0, 15.0, 9.0])              # aachen, berlin, cologne, dresden
S4 = list(permutations(range(4)))
orbit_t = {tuple(temps[np.argsort(p)]) for p in S4}
assert len(orbit_t) == 24                              # four distinct values: 4! rearrangements
print("demo 4 OK - orbit of corner A is all 4 corners; orbit of the temperature vector has 24 points")

# --------------------------------------------------- demo 5: invariance, equivariance
permute = lambda p, t: t[np.argsort(p)]                # (p.t)(x) = t(p^-1 x), as in demo 3
mean = lambda t: t.mean()                              # invariant
center = lambda t: t - t.mean()                        # equivariant
for p in S4:
    pt = permute(p, temps)
    assert np.isclose(mean(pt), mean(temps))
    assert np.allclose(center(pt), permute(p, center(temps)))
    # composing: equivariant after equivariant is equivariant; invariant after equivariant is invariant
    assert np.allclose(np.abs(center(pt)), permute(p, np.abs(center(temps))))
    assert np.isclose(np.max(center(pt)), np.max(center(temps)))
print("demo 5 OK - mean is S4-invariant, centering is S4-equivariant, and their compositions behave")

# -------------------------------------- demo 6: shift-equivariant linear maps = convolutions
n = 8
P = np.roll(np.eye(n), 1, axis=0)                      # cyclic shift: (P x)_i = x_{i-1}
# All W with W P = P W form a linear subspace of R^{n x n}; compute its dimension.
A = np.kron(np.eye(n), P) - np.kron(P.T, np.eye(n))    # vec(PW - WP) = A vec(W)
dim = n * n - np.linalg.matrix_rank(A)
assert dim == n                                        # n free numbers, not n^2
c = rng.normal(size=n)                                 # any first column ...
W = np.column_stack([np.roll(c, j) for j in range(n)]) # ... shifted: a circulant matrix
assert np.allclose(W @ P, P @ W)
x = rng.normal(size=n)
assert np.allclose(W @ x, [sum(c[(i - j) % n] * x[j] for j in range(n)) for i in range(n)])
print(f"demo 6 OK - shift-equivariant linear maps on R^{n}: a {dim}-dimensional space, all circular convolutions")

# The 2D version on a small torus: images on an m x m grid that wraps around, shifted by rows and columns.
m2 = 6
Pr = np.kron(np.roll(np.eye(m2), 1, axis=0), np.eye(m2))   # shift rows
Pc = np.kron(np.eye(m2), np.roll(np.eye(m2), 1, axis=0))   # shift columns
A2 = np.vstack([np.kron(np.eye(m2 * m2), S) - np.kron(S.T, np.eye(m2 * m2)) for S in (Pr, Pc)])
dim2 = (m2 * m2) ** 2 - np.linalg.matrix_rank(A2)
assert dim2 == m2 * m2                                  # one full-size filter: m^2 numbers, not m^4
N = 224 * 224
assert N * N == 2_517_630_976
print(f"demo 6 OK - on a {m2}x{m2} torus the equivariant maps form a {dim2}-dim space; "
      f"for 224x224: dense {N * N:,}, equivariant {N:,}, 3x3 filter 9")

# Figure: shift-then-layer versus layer-then-shift, for a convolution and a dense layer.
m, s = 32, 6
grid = np.arange(m)
signal = np.exp(-0.5 * ((grid - 10) / 2.5) ** 2) + 0.6 * np.exp(-0.5 * ((grid - 20) / 1.5) ** 2)
kernel = np.array([0.5, 1.0, -0.8])                    # 3 weights, applied everywhere
conv = lambda v: sum(kernel[k] * np.roll(v, k - 1) for k in range(3))
Wd = rng.normal(scale=0.3, size=(m, m))                # 1,024 weights, no sharing
dense = lambda v: Wd @ v
shift = lambda v: np.roll(v, s)
assert np.allclose(conv(shift(signal)), shift(conv(signal)))
assert not np.allclose(dense(shift(signal)), shift(dense(signal)))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False, constrained_layout=True)
for ax, layer, title in [(axes[0], conv, "Convolution (3 weights)"),
                         (axes[1], dense, "Dense layer (1,024 weights)")]:
    ax.plot(grid, layer(shift(signal)), color="#1d4ed8", lw=2.6, label="shift, then layer")
    ax.plot(grid, shift(layer(signal)), color="#b91c1c", lw=2.0, ls="--", label="layer, then shift")
    ax.set_title(title)
    ax.set_xlabel("position on the ring")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=12, loc="upper right")
fig.savefig(f"{OUT}/blog-math-gdl-02-shift-equivariance.png", dpi=150)
print("demo 6 OK - figure saved (convolution: curves coincide; dense: they do not)")

# ------------------------------------------ demo 7: the review's group convolution formula
# (f * psi)(x) = sum_g f(g.x) psi(g^-1). Test it under both conventions for acting on functions:
#   with_inverse=True:  (h.f)(x) = f(h^-1 . x)   (a left action, as in demo 3)
#   with_inverse=False: (h.f)(x) = f(h . x)
def gconv_is_equivariant(G, X, act, inverse, with_inverse, trials=50):
    move = (lambda h: inverse(h)) if with_inverse else (lambda h: h)
    for _ in range(trials):
        f_ = {x: rng.normal() for x in X}
        k_ = {g: rng.normal() for g in G}
        conv_ = lambda fn: {x: sum(fn[act(g, x)] * k_[inverse(g)] for g in G) for x in X}
        for h in G:
            hf = {x: f_[act(move(h), x)] for x in X}
            out, base = conv_(hf), conv_(f_)
            if not all(np.isclose(out[x], base[act(move(h), x)]) for x in X):
                return False
    return True


Z8 = list(range(8))
for with_inverse in (True, False):
    assert gconv_is_equivariant(Z8, Z8, lambda g, x: (g + x) % 8, lambda g: (-g) % 8, with_inverse)
    assert not gconv_is_equivariant(S3, list(range(3)), apply, inv, with_inverse)
print("demo 7 OK - under both conventions: equivariant for the abelian C8, not for S3")

# ----------------------------- demo 8: overview figure, an orbit through an equivariant network
F = np.zeros((9, 9))
F[1:8, 2] = 1                                          # an asymmetric letter F
F[1, 2:7] = 1
F[4, 2:6] = 1
K = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])   # unchanged by 90-degree turns


def layer(img):
    """Circular 3x3 convolution with K, then ReLU: one C4-equivariant layer."""
    out = sum(K[i + 1, j + 1] * np.roll(img, (-i, -j), axis=(0, 1))
              for i in (-1, 0, 1) for j in (-1, 0, 1))
    return np.maximum(out, 0.0)


readout = lambda h: h.sum()                            # invariant: forgets where things are
inputs = [np.rot90(F, k) for k in range(4)]
feats = [layer(img) for img in inputs]
for k in range(4):
    assert np.allclose(feats[k], np.rot90(feats[0], k))                  # equivariant
    assert np.isclose(readout(feats[k]), readout(feats[0]))              # invariant

fig, axes = plt.subplots(2, 4, figsize=(11, 6.2), constrained_layout=True)
for k in range(4):
    axes[0, k].imshow(inputs[k], cmap="Greys", vmin=0, vmax=1)
    axes[0, k].set_title(f"rotate {90 * k}°")
    axes[1, k].imshow(feats[k], cmap="Blues", vmin=0, vmax=feats[0].max())
    axes[1, k].set_xlabel(f"sum = {readout(feats[k]):.0f}")
    for ax in axes[:, k]:
        ax.set_xticks([])
        ax.set_yticks([])
axes[0, 0].set_ylabel("input")
axes[1, 0].set_ylabel("feature map")
fig.savefig(f"{OUT}/blog-math-gdl-02-orbit-overview.png", dpi=150)
print(f"demo 8 OK - feature maps rotate with the input; readout is {readout(feats[0]):.0f} for all four")

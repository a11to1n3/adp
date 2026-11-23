"""Run the Math for GDL Part 8 demos end to end and save the post's figures.

Mirrors blog/math-gdl-08-graphs.ipynb. Run from the repo root:
    python3 scripts/run_math_gdl_08_demos.py
"""
import heapq
from itertools import permutations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14})
OUT = "assets/images"
BLUE, RED, GREEN, GREY, INK = "#1d4ed8", "#b91c1c", "#15803d", "#6b7280", "#111827"
PALETTE = ["#1d4ed8", "#b91c1c", "#15803d", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d"]


def adjacency(n, edges):
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    return A


def cycle(n, start=0):
    return [(start + i, start + (i + 1) % n) for i in range(n)]


# The four pairs used in the post and its widget. Each pair has the same number of nodes and edges
# and the same degrees, and no two graphs in a pair are isomorphic.
PAIRS = {
    "hexagon vs two triangles": ((6, cycle(6)), (6, cycle(3) + [(3 + i, 3 + (i + 1) % 3) for i in range(3)])),
    "decalin vs bicyclopentyl": (
        (10, [(0, 1), (0, 2), (2, 3), (3, 4), (4, 5), (5, 1), (0, 6), (6, 7), (7, 8), (8, 9), (9, 1)]),
        (10, [(0, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 6), (6, 7), (7, 8), (8, 9), (9, 1), (0, 1)])),
    "cube vs Möbius ladder": (
        (8, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]),
        (8, cycle(8) + [(i, i + 4) for i in range(4)])),
    "path vs star": ((4, [(0, 1), (1, 2), (2, 3)]), (4, [(0, 1), (0, 2), (0, 3)])),
}


# ------------------------------------------------------------- demo 1: the opening puzzle
# 1-WL colour refinement: every node starts with the same colour; each round, a node's new colour is
# (its colour, the multiset of its neighbours' colours). Colours are shared across both graphs so the
# resulting histograms can be compared.
def wl_histograms(graphs, rounds=None):
    adjs = [adjacency(n, e) for n, e in graphs]
    colours = [[0] * n for n, _ in graphs]
    history = [colours]
    for _ in range(rounds or max(n for n, _ in graphs)):
        table, new = {}, []
        for A, col in zip(adjs, colours):
            sig = [(col[i], tuple(sorted(col[j] for j in np.nonzero(A[i])[0]))) for i in range(len(col))]
            new.append([table.setdefault(s, len(table)) for s in sig])
        colours = new
        history.append(colours)
    return history


def histogram(col):
    return sorted(np.bincount(col).tolist())


def is_isomorphic(g, h):
    (n, e1), (m, e2) = g, h
    if n != m or len(e1) != len(e2):
        return False
    A, B = adjacency(n, e1), adjacency(m, e2)
    return any(np.array_equal(A[np.ix_(p, p)], B) for p in permutations(range(n)))


WL_SAME = {}
for name, (g, h) in PAIRS.items():
    hist = wl_histograms([g, h])
    # same number of nodes of every colour, in every round (colours are shared between the two graphs)
    WL_SAME[name] = all(np.array_equal(np.bincount(a, minlength=max(a + b) + 1), np.bincount(b, minlength=max(a + b) + 1))
                        for a, b in hist)
    if g[0] <= 8:
        assert not is_isomorphic(g, h), name
assert WL_SAME == {"hexagon vs two triangles": True, "decalin vs bicyclopentyl": True,
                   "cube vs Möbius ladder": True, "path vs star": False}


# Any message-passing network computes features from exactly what WL sees, so it cannot do better.
# Here: 200 random networks of 3 layers, sum aggregation, tanh, sum readout.
def random_mpnn(A, rng, layers=3, width=8):
    x = np.ones((len(A), 1))
    for _ in range(layers):
        W1, W2 = rng.normal(size=(x.shape[1], width)), rng.normal(size=(x.shape[1], width))
        x = np.tanh(x @ W1 + A @ x @ W2)
    return x.sum(0)


hexagon, triangles = (adjacency(*g) for g in PAIRS["hexagon vs two triangles"])
gaps = []
for seed in range(200):
    out1 = random_mpnn(hexagon, np.random.default_rng(seed))
    out2 = random_mpnn(triangles, np.random.default_rng(seed))
    gaps.append(np.max(np.abs(out1 - out2)))
assert max(gaps) < 1e-12
# Yet two numbers tell them apart: connected components (from the Laplacian) and triangles.
def laplacian(A):
    return np.diag(A.sum(1)) - A


SPECTRA = {name: [np.round(np.linalg.eigvalsh(laplacian(adjacency(*g))), 6) for g in pair] for name, pair in PAIRS.items()}
assert np.allclose(SPECTRA["hexagon vs two triangles"][0], [0, 1, 1, 3, 3, 4])
assert np.allclose(SPECTRA["hexagon vs two triangles"][1], [0, 0, 3, 3, 3, 3])
for name in PAIRS:
    assert not np.allclose(*SPECTRA[name]), name               # the spectrum separates every pair here
triangles_count = lambda A: int(round(np.trace(A @ A @ A) / 6))
assert (triangles_count(hexagon), triangles_count(triangles)) == (0, 2)
print("demo 1 OK - WL and 200 random message-passing networks cannot tell hexagon from two triangles "
      f"(largest output gap {max(gaps):.0e}); Laplacian spectra {SPECTRA['hexagon vs two triangles'][0].tolist()} vs "
      f"{SPECTRA['hexagon vs two triangles'][1].tolist()}; triangles 0 vs 2")


# Fig. 1 (static fallback): the two graphs with their stable WL colours, and their spectra.
def circle_layout(n, centre=(0, 0), r=1.0, phase=np.pi / 2):
    t = phase + 2 * np.pi * np.arange(n) / n
    return np.c_[centre[0] + r * np.cos(t), centre[1] + r * np.sin(t)]


LAYOUT = {
    "hexagon": circle_layout(6),
    "two triangles": np.vstack([circle_layout(3, (-1.15, 0), 0.75), circle_layout(3, (1.15, 0), 0.75)]),
}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.25]})
final = wl_histograms(list(PAIRS["hexagon vs two triangles"]))[-1]
for ax, (label, A), col in zip(axes[:2], [("hexagon", hexagon), ("two triangles", triangles)], final):
    P = LAYOUT[label]
    for i, j in zip(*np.nonzero(np.triu(A))):
        ax.plot(*P[[i, j]].T, color=GREY, lw=2, zorder=1)
    ax.scatter(*P.T, s=420, c=[PALETTE[c % 8] for c in col], edgecolors="white", linewidths=2, zorder=2)
    ax.set(xlim=(-2.1, 2.1), ylim=(-1.4, 1.4), aspect="equal", xticks=[], yticks=[])
    ax.set_title(label, fontsize=14)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].text(0, -1.35, "every node: 2 neighbours, same colour", ha="center", fontsize=11, color=GREY)
axes[1].text(0, -1.35, "every node: 2 neighbours, same colour", ha="center", fontsize=11, color=GREY)
for k, (vals, col, off) in enumerate([(SPECTRA["hexagon vs two triangles"][0], BLUE, -0.12), (SPECTRA["hexagon vs two triangles"][1], RED, 0.12)]):
    axes[2].scatter(vals, np.full(6, k) + 0 * off, s=90, color=col, zorder=2)
    for v, c in zip(*np.unique(vals, return_counts=True)):
        if c > 1:
            axes[2].annotate(f"×{c}", (v, k), xytext=(0, 10), textcoords="offset points", ha="center", color=col, fontsize=12)
axes[2].set(yticks=[0, 1], yticklabels=["hexagon", "two triangles"], ylim=(-0.6, 1.6), xlim=(-0.4, 4.4),
            xlabel="eigenvalues of the graph Laplacian")
axes[2].axvline(0, color=GREY, lw=0.8, ls="--")
axes[2].set_title("the spectrum tells them apart", fontsize=14)
fig.savefig(f"{OUT}/blog-math-gdl-08-wl.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 2: graphs as matrices, paths, distances
# The review's weighted example (undirected): w(1,2)=2, w(1,3)=4, w(2,3)=1, w(3,4)=3. Shortest paths
# by Dijkstra give d(1,3) = 3 (through 2) and diameter 6.
W = {(0, 1): 2, (0, 2): 4, (1, 2): 1, (2, 3): 3}
nbr = {i: [] for i in range(4)}
for (i, j), w in W.items():
    nbr[i].append((j, w))
    nbr[j].append((i, w))


def dijkstra(src, nbr):
    dist = {src: 0}
    heap = [(0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in nbr[u]:
            if d + w < dist.get(v, np.inf):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist


Dm = np.array([[dijkstra(i, nbr).get(j, np.inf) for j in range(4)] for i in range(4)])
assert Dm[0, 2] == 3 and Dm[0, 3] == 6 and Dm.max() == 6
# The shortest-path distance is a metric: symmetric, zero only on the diagonal, triangle inequality.
assert np.allclose(Dm, Dm.T) and all(Dm[i, k] <= Dm[i, j] + Dm[j, k] for i in range(4) for j in range(4) for k in range(4))
# The review fills missing pairs with weight 0. In an adjacency matrix 0 means "no edge", but read as a
# path weight it means "free": treat the missing pairs as zero-weight edges and the distances collapse.
nbr0 = {i: [(j, W.get((min(i, j), max(i, j)), 0)) for j in range(4) if j != i] for i in range(4)}
d0 = dijkstra(0, nbr0)
assert d0[3] == 0 and d0[1] == 0 and d0[2] == 1                  # d(1,4) drops from 6 to 0, d(1,3) from 3 to 1
rng = np.random.default_rng(8)
print("demo 2 OK - weighted example: d(1,3) = 3, diameter 6, shortest paths form a metric; "
      "reading the missing pairs as weight-0 edges drops d(1,4) from 6 to 0")

# ------------------------------------------------------------- demo 3: geometric graphs
# k-nearest-neighbour graphs are not k-regular: once edges are made undirected, some nodes gain extra
# neighbours. And they can be disconnected: two far-apart clusters never link up.
pts = np.r_[rng.normal(0, 0.3, size=(40, 2)), rng.normal(0, 0.3, size=(40, 2)) + [6, 0]]
d2 = ((pts[:, None] - pts[None]) ** 2).sum(-1)
np.fill_diagonal(d2, np.inf)
k = 4
knn = np.zeros((80, 80))
for i in range(80):
    knn[i, np.argsort(d2[i])[:k]] = 1
knn = np.maximum(knn, knn.T)                                    # undirected
deg = knn.sum(1)
L_knn = laplacian(knn)
n_components = int(np.sum(np.abs(np.linalg.eigvalsh(L_knn)) < 1e-9))
assert deg.min() == k and deg.max() > k and n_components == 2
KNN = (int(deg.min()), int(deg.max()), n_components)
assert KNN == (4, 8, 2)
# Homophily: the fraction of edges joining nodes of the same class.
labels = np.r_[np.zeros(40), np.ones(40)]
edges = np.argwhere(np.triu(knn))
homophily = np.mean(labels[edges[:, 0]] == labels[edges[:, 1]])
assert homophily == 1.0
print(f"demo 3 OK - 4-NN graph on two clusters: degrees {KNN[0]} to {KNN[1]}, {KNN[2]} connected components; "
      f"homophily {homophily:.2f}")

# ------------------------------------------------------------- demo 4: permutations
# Relabelling nodes: A -> P A P^T, X -> P X. Sum, mean and max readouts do not change; a message-passing
# layer's output is permuted the same way (equivariance).
X = np.array([[1.0, 2], [3, 4], [5, 6]])
P = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
for agg in (np.sum, np.mean, np.max):
    assert np.allclose(agg(X, axis=0), agg(P @ X, axis=0))
assert np.allclose((P @ X).sum(0), [9, 12])
# (The review writes sum_i (PX)_i = sum_i P x_i = P sum_i x_i. P is 3 x 3 and acts on the node index;
# each x_i has 2 entries, so P x_i is not defined. The readout is invariant, not equivariant.)
A = adjacency(6, PAIRS["hexagon vs two triangles"][0][1] + [(0, 3)])
Xn = rng.normal(size=(6, 3))
W1, W2 = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
layer = lambda A, X: np.tanh(X @ W1 + A @ X @ W2)
for _ in range(20):
    Pm = np.eye(6)[rng.permutation(6)]
    assert np.allclose(layer(Pm @ A @ Pm.T, Pm @ Xn), Pm @ layer(A, Xn))      # equivariant
    assert np.allclose(np.linalg.eigvalsh(Pm @ A @ Pm.T), np.linalg.eigvalsh(A))
    assert np.allclose(np.sort((Pm @ A @ Pm.T).sum(1)), np.sort(A.sum(1)))    # degrees are permuted, not changed
print("demo 4 OK - sum/mean/max readouts are invariant; a message-passing layer is permutation equivariant; "
      "spectrum and degree multiset survive relabelling")

# ------------------------------------------------------------- demo 5: the graph Laplacian
# L = D - A. Its quadratic form is the Dirichlet energy: x^T L x = sum over edges of (x_i - x_j)^2.
# So L is positive semidefinite, and x^T L x = 0 exactly for signals constant on each connected piece:
# the multiplicity of eigenvalue 0 counts the pieces. On a cycle graph its eigenvectors are the discrete
# Fourier waves of Part 7, with eigenvalues 2 - 2 cos(2 pi k / N).
for name, pair in PAIRS.items():
    for n, e in pair:
        A = adjacency(n, e)
        L = laplacian(A)
        x = rng.normal(size=n)
        assert np.isclose(x @ L @ x, sum((x[i] - x[j]) ** 2 for i, j in e))
        assert np.linalg.eigvalsh(L).min() > -1e-12
assert [int(np.sum(np.abs(SPECTRA["hexagon vs two triangles"][i]) < 1e-9)) for i in (0, 1)] == [1, 2]
N = 64
C = adjacency(N, cycle(N))
Lc = laplacian(C)
kk = np.arange(N)
assert np.allclose(np.sort(np.linalg.eigvalsh(Lc)), np.sort(2 - 2 * np.cos(2 * np.pi * kk / N)))
wave = np.exp(2j * np.pi * 5 * np.arange(N) / N)
assert np.allclose(Lc @ wave, (2 - 2 * np.cos(2 * np.pi * 5 / N)) * wave)
# For a fine cycle, L / h^2 is minus the second derivative: the graph Laplacian is -Delta, which is why
# its energy is +|grad|^2 (Part 4's Proposition 4, with the sign the review drops).
h = 2 * np.pi / N
xs = np.arange(N) * h
assert np.allclose((Lc @ np.sin(3 * xs)) / h**2, 9 * np.sin(3 * xs), rtol=0.01)
# The normalised Laplacian I - D^{-1/2} A D^{-1/2} has eigenvalues in [0, 2]; 2 appears exactly for
# bipartite pieces (the cube, the hexagon) and not for odd cycles (the triangles, the Möbius ladder).
def norm_lap(A):
    d = 1 / np.sqrt(A.sum(1))
    return np.eye(len(A)) - d[:, None] * A * d[None, :]


TOP = {}
for name, pair in PAIRS.items():
    for idx, g in enumerate(pair):
        ev = np.linalg.eigvalsh(norm_lap(adjacency(*g)))
        assert ev.min() > -1e-12 and ev.max() < 2 + 1e-12
        TOP[(name, idx)] = ev.max()
assert np.isclose(TOP[("hexagon vs two triangles", 0)], 2) and TOP[("hexagon vs two triangles", 1)] < 2 - 1e-6
assert np.isclose(TOP[("cube vs Möbius ladder", 0)], 2) and TOP[("cube vs Möbius ladder", 1)] < 2 - 1e-6
print("demo 5 OK - x^T L x = sum of squared edge differences; zero eigenvalues count components (1 vs 2); "
      "cycle graph eigenvectors are Fourier waves; L/h^2 = -d^2/dx^2; normalised spectrum in [0, 2], "
      "2 only for bipartite graphs")

# ------------------------------------------------------------- demo 6: graph Fourier and filtering
# On a 10 x 10 grid graph, a smooth signal plus noise. The graph Fourier transform is U^T f; keeping
# the low graph frequencies (a low-pass filter) removes most of the noise, like Part 7's cutoff.
side = 10
gridA = np.zeros((side * side, side * side))
for r in range(side):
    for c in range(side):
        i = r * side + c
        if c + 1 < side:
            gridA[i, i + 1] = gridA[i + 1, i] = 1
        if r + 1 < side:
            gridA[i, i + side] = gridA[i + side, i] = 1
lam, U = np.linalg.eigh(laplacian(gridA))
rr, cc = np.divmod(np.arange(side * side), side)
smooth = np.cos(np.pi * rr / 9) + 0.5 * np.cos(np.pi * cc / 9)
noisy = smooth + 0.4 * np.random.default_rng(9).normal(size=side * side)
coef = U.T @ noisy
assert np.allclose(U @ coef, noisy) and np.allclose(U.T @ U, np.eye(side * side))
err = lambda f: np.linalg.norm(f - smooth) / np.linalg.norm(smooth)
filtered = {K: U[:, :K] @ coef[:K] for K in (1, 5, 10, 20, 50, 100)}
FILTER_ERR = {K: err(f) for K, f in filtered.items()}
assert FILTER_ERR[10] < 0.5 * FILTER_ERR[100] and np.isclose(FILTER_ERR[100], err(noisy))
BEST_GRID_K = min(FILTER_ERR, key=FILTER_ERR.get)
assert [round(FILTER_ERR[K], 3) for K in (100, 10)] == [0.486, 0.152] and BEST_GRID_K == 5
# Heat flow on the graph, exp(-tL), is the same kind of low-pass filter.
heat = U @ np.diag(np.exp(-0.5 * lam)) @ U.T
assert err(heat @ noisy) < err(noisy)
# A graph convolution step x -> D~^(-1/2) A~ D~^(-1/2) x (self-loops added) equals one Euler step of size 1
# of heat flow on the normalised Laplacian of the graph with self-loops. Repeated, it flattens every signal
# on a connected graph towards a multiple of sqrt(degree): the features lose all detail (oversmoothing).
At = adjacency(6, cycle(6) + [(0, 3)]) + np.eye(6)              # hexagon plus a chord, with self-loops
dt = 1 / np.sqrt(At.sum(1))
M = dt[:, None] * At * dt[None, :]
Lt = np.eye(len(At)) - M
x0 = np.random.default_rng(4).normal(size=len(At))
assert np.allclose(M @ x0, x0 - Lt @ x0)
xk = np.linalg.matrix_power(M, 200) @ x0
target_dir = np.sqrt(At.sum(1)) / np.linalg.norm(np.sqrt(At.sum(1)))
assert abs(abs(xk @ target_dir) / np.linalg.norm(xk) - 1) < 1e-9
# Laplacian eigenvectors as positional encodings are not invariant: -u is as valid as u, and NumPy may
# return either. Relabel the nodes and recompute: the encodings can come back with flipped signs.
u2 = U[:, 1]
assert np.allclose(laplacian(gridA) @ (-u2), lam[1] * (-u2))
Pg = np.eye(side * side)[np.random.default_rng(2).permutation(side * side)]
lam_p, U_p = np.linalg.eigh(Pg @ laplacian(gridA) @ Pg.T)
assert np.allclose(lam_p, lam)
# The eigenvalue lam[1] is repeated on the square grid (x and y directions), so even the basis, not just
# the sign, is arbitrary: the permuted solver's vectors are a rotation of the relabelled originals.
assert abs(lam[1] - lam[2]) < 1e-9
proj = (Pg @ U[:, 1:3]).T @ U_p[:, 1:3]
assert np.allclose(proj @ proj.T, np.eye(2), atol=1e-9)
print(f"demo 6 OK - graph Fourier on a 10x10 grid: noisy error {FILTER_ERR[100]:.3f}, keeping 10 lowest "
      f"frequencies {FILTER_ERR[10]:.3f}, best K = {BEST_GRID_K}; heat flow smooths; Laplacian eigenvectors are "
      "defined only up to sign (and basis, for repeated eigenvalues)")

# Fig. 2: low, middle and high graph frequencies on the grid, and low-pass filtering.
fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), constrained_layout=True)
for ax, (idx, title) in zip(axes[:3], [(1, f"eigenvector, λ = {lam[1]:.2f}"), (20, f"eigenvector, λ = {lam[20]:.2f}"),
                                       (99, f"eigenvector, λ = {lam[99]:.2f}")]):
    ax.imshow(U[:, idx].reshape(side, side), cmap="RdBu", vmin=-0.25, vmax=0.25)
    ax.set(xticks=[], yticks=[])
    ax.set_title(title, fontsize=13)
lo, hi = smooth.min() - 0.8, smooth.max() + 0.8
axes[3].imshow(noisy.reshape(side, side), cmap="Greys", vmin=lo, vmax=hi)
axes[3].set(xticks=[], yticks=[])
axes[3].set_title(f"noisy signal ({100 * FILTER_ERR[100]:.0f}% off)", fontsize=13)
axes[4].imshow(filtered[10].reshape(side, side), cmap="Greys", vmin=lo, vmax=hi)
axes[4].set(xticks=[], yticks=[])
axes[4].set_title(f"10 lowest kept ({100 * FILTER_ERR[10]:.0f}% off)", fontsize=13)
fig.savefig(f"{OUT}/blog-math-gdl-08-fourier.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 7: graph homomorphisms
def is_hom(F, g, h):
    Ah = adjacency(*h)
    return all(Ah[F[i], F[j]] for i, j in g[1])


C6, K3, C10 = (6, cycle(6)), (3, [(0, 1), (1, 2), (0, 2)]), (10, cycle(10))
P11 = (11, [(i, i + 1) for i in range(10)])
assert is_hom([i % 3 for i in range(6)], C6, K3)
assert is_hom([i % 10 for i in range(11)], P11, C10)
# A graph has a homomorphism to a single edge K2 exactly when it is bipartite: the hexagon does, a
# triangle does not (try all 2^3 maps).
K2 = (2, [(0, 1)])
assert is_hom([i % 2 for i in range(6)], C6, K2)
assert not any(is_hom([(m >> b) & 1 for b in range(3)], K3, K2) for m in range(8))
print("demo 7 OK - homomorphisms C6 -> K3, P11 -> C10, C6 -> K2 exist; none from a triangle to an edge")
print("all demos OK")

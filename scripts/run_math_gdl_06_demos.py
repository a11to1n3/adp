"""Run the Math for GDL Part 6 demos end to end and save the post's figures.

Mirrors blog/math-gdl-06-manifolds.ipynb. Run from the repo root:
    python3 scripts/run_math_gdl_06_demos.py
"""
import heapq

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.spatial import cKDTree

plt.rcParams.update({"font.size": 14})
OUT = "assets/images"
BLUE, RED, GREEN, GREY, INK = "#1d4ed8", "#b91c1c", "#15803d", "#6b7280", "#111827"


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    th = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(th), r * np.sin(th), z]


def frame(p):
    """An orthonormal basis (e1, e2) of the tangent plane at p: a gauge at p."""
    h = np.array([1.0, 0, 0]) if abs(p[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(h - (h @ p) * p)
    return e1, np.cross(p, e1)


# ------------------------------------------------------------- demo 1: the opening puzzle
# A wind field on the sphere: a tangent vector at every point. Three ingredients, each a smooth
# tangent field: a uniform flow (projected onto the sphere), a stretching flow (the gradient of a
# quadratic), and a spin about an axis. Wherever the field is zero there is no wind: a calm point.
FLOW = np.array([0.3, -0.5, 0.8])
STRETCH = np.diag([1.0, 0.2, -0.9])
SPIN = unit(np.array([0.2, 0.9, 0.4]))


def wind(P, t, s, r):
    """Wind at the points P (rows on the unit sphere) for flow t, stretch s and spin r."""
    W = t * FLOW + s * P @ STRETCH
    W = W - (W * P).sum(-1, keepdims=True) * P               # keep only the part tangent to the sphere
    return W + r * np.cross(SPIN, P)


def calm_points(t, s, r, n=12000):
    """Zeros of the wind field and their indices (how many turns the wind makes around each one)."""
    P = fibonacci_sphere(n)
    speed = np.linalg.norm(wind(P, t, s, r), axis=1)
    near = cKDTree(P).query(P, k=13)[1][:, 1:]                # 12 nearest neighbours of each sample
    found = []
    slow = speed <= np.quantile(speed, 0.02)                  # and the slowest 2%, for calm points close together
    for i in np.where((speed <= speed[near].min(1)) | slow)[0]:   # start Newton at local minima of the wind speed
        p = P[i].copy()
        for _ in range(40):                                  # Newton's method in the tangent plane
            e1, e2 = frame(p)
            F = lambda u: (lambda v: np.array([v @ e1, v @ e2]))(wind(unit(p + u[0] * e1 + u[1] * e2)[None], t, s, r)[0])
            F0, h = F(np.zeros(2)), 1e-7
            J = np.c_[(F(np.array([h, 0])) - F0) / h, (F(np.array([0, h])) - F0) / h]
            du = -np.linalg.solve(J, F0)
            p = unit(p + du[0] * e1 + du[1] * e2)
            if np.linalg.norm(du) < 1e-14:
                break
        if np.linalg.norm(wind(p[None], t, s, r)) < 1e-10 and all(np.linalg.norm(p - q) > 1e-6 for q, _ in found):
            e1, e2 = frame(p)
            phi = np.linspace(0, 2 * np.pi, 361)
            ring = np.cos(1e-3) * p + np.sin(1e-3) * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
            V = wind(ring, t, s, r)
            ang = np.unwrap(np.arctan2(V @ e2, V @ e1))
            found.append((p, int(round((ang[-1] - ang[0]) / (2 * np.pi)))))
    return found


SETTINGS = {"flow only": (1, 0, 0), "spin only": (0, 0, 1), "stretch only": (0, 1, 0), "Fig. 1 weather": (0.35, 1, 0.3)}
CALM = {name: calm_points(*v) for name, v in SETTINGS.items()}
for name, zs in CALM.items():
    assert sum(i for _, i in zs) == 2, name                   # Poincare-Hopf: the indices add up to chi(sphere) = 2
assert [sorted(i for _, i in CALM[k]) for k in ("flow only", "spin only")] == [[1, 1], [1, 1]]
assert sorted(i for _, i in CALM["stretch only"]) == [-1, -1, 1, 1, 1, 1]
assert sorted(i for _, i in CALM["Fig. 1 weather"]) == [-1, -1, 1, 1, 1, 1]
rng = np.random.default_rng(6)
counts = []
for _ in range(100):
    t, s, r = rng.uniform(-1, 1, 3)
    zs = calm_points(t, s, r)
    assert len(zs) >= 2 and sum(i for _, i in zs) == 2
    counts.append(len(zs))
# A torus has chi = 0, and it does have a wind field with no calm point: blow around the hole, along the tube.
U, V = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, 2 * np.pi, 40))
dU = np.stack([-(2 + np.cos(V)) * np.sin(U), (2 + np.cos(V)) * np.cos(U), 0 * U], -1)   # d/du of the torus map
assert np.linalg.norm(dU, axis=-1).min() >= 1 - 1e-12
print(f"demo 1 OK - calm points: " + "; ".join(f"{k} {sorted(i for _, i in v)}" for k, v in CALM.items()) +
      f"; 100 random fields: {min(counts)} to {max(counts)} calm points, indices always add up to 2")

# Fig. 1 (static fallback): the Fig. 1 weather seen from two sides.
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), constrained_layout=True)
grid = fibonacci_sphere(900)
for ax, (az, title) in zip(axes, [(0.0, "front"), (np.pi, "back")]):
    c, s_ = np.cos(az), np.sin(az)
    R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, np.cos(-0.35), -np.sin(-0.35)], [0, np.sin(-0.35), np.cos(-0.35)]])
    view = lambda X: X @ R                                    # rotate, then look down the y axis (x right, z up)
    G = view(grid)
    W = view(wind(grid, *SETTINGS["Fig. 1 weather"]))
    front = G[:, 1] < 0
    ax.add_patch(plt.Circle((0, 0), 1, fc="#f3f4f6", ec=GREY, lw=1.2))
    ax.quiver(G[front, 0], G[front, 2], W[front, 0], W[front, 2], color=INK, angles="xy", scale_units="xy",
              scale=9, width=0.0035, headwidth=4)
    for p, idx in CALM["Fig. 1 weather"]:
        q = view(p[None])[0]
        if q[1] < 0:
            ax.plot(q[0], q[2], "o", ms=13, color=GREEN if idx > 0 else RED, mec="white", mew=1.5)
            ax.annotate(f"{idx:+d}", (q[0], q[2]), xytext=(9, 7), textcoords="offset points", fontsize=14,
                        color=GREEN if idx > 0 else RED, weight="bold")
    ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), aspect="equal", xticks=[], yticks=[])
    ax.set_title(f"{title} of the globe", fontsize=14)
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.savefig(f"{OUT}/blog-math-gdl-06-wind.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 2: charts and atlases
# Stereographic projection from the north pole N = (0, 0, 1) and from the south pole flattens the
# sphere minus one point onto the plane. Together the two charts cover the sphere, and on their
# overlap the change of chart is u -> u / |u|^2, which is smooth away from 0.
phi_N = lambda P: P[:, :2] / (1 - P[:, 2:3])
phi_S = lambda P: P[:, :2] / (1 + P[:, 2:3])
phi_N_inv = lambda U: np.c_[2 * U, (U * U).sum(1) - 1] / (1 + (U * U).sum(1))[:, None]
P = fibonacci_sphere(5000)
P = P[np.abs(P[:, 2]) < 0.999]                                # the overlap: neither pole
assert np.allclose(phi_N_inv(phi_N(P)), P)                     # the chart is invertible on its domain
uN, uS = phi_N(P), phi_S(P)
assert np.allclose(uS, uN / (uN * uN).sum(1, keepdims=True))   # transition map: inversion in the unit circle
# The review's definition of a smooth manifold asks only that, for each pair of points, SOME pair of
# charts has a smooth transition. On R take the two charts x and x^3. The pair (x, x) always works,
# yet the transition from x^3 to x is the cube root, whose derivative blows up at 0.
hs = 10.0 ** -np.arange(1, 13)
cube_root_slopes = np.cbrt(hs) / hs
assert np.all(np.diff(cube_root_slopes) > 0) and cube_root_slopes[-1] > 1e7
# x^3 is a homeomorphism of R (continuous, bijective, continuous inverse) but not a diffeomorphism.
xs = np.linspace(-2, 2, 4001)
assert np.allclose(np.cbrt(xs**3), xs) and np.all(np.diff(xs**3) > 0)
print("demo 2 OK - stereographic charts invert; transition is u/|u|^2; cube root has unbounded slope at 0")

# Fig. 2: stereographic projection from the north pole, and the two charts' images of latitude circles.
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1, 1]})
t = np.linspace(0, 2 * np.pi, 400)
a1.plot(np.cos(t), np.sin(t), color=INK, lw=1.6)
a1.axhline(0, color=GREY, lw=1)
a1.plot([0], [1], "o", color=INK, ms=7)
a1.annotate("N", (0, 1), xytext=(-16, 4), textcoords="offset points", fontsize=14)
for ang, col in [(np.radians(215), BLUE), (np.radians(-50), BLUE), (np.radians(35), RED), (np.radians(145), RED)]:
    q = np.array([np.cos(ang), np.sin(ang)])
    u = q[0] / (1 - q[1])
    a1.plot([0, u], [1, 0], color=col, lw=1, ls="--")
    a1.plot([q[0]], [q[1]], "o", color=col, ms=7)
    a1.plot([u], [0], "s", color=col, ms=7)
a1.text(0, -1.3, "southern half → inside the unit circle", color=BLUE, fontsize=12, ha="center")
a1.text(0, 1.3, "northern half → outside it", color=RED, fontsize=12, ha="center")
a1.set(xlim=(-2.4, 2.4), ylim=(-1.5, 1.5), aspect="equal", xticks=[], yticks=[])
a1.set_title("Projecting from the north pole (side view)", loc="left", fontsize=13)
lats = [-45, -20, 0, 20, 45]
cols = ["#1e3a8a", "#3b82f6", INK, "#ef4444", "#7f1d1d"]
for ax, sign, name in [(a2, 1, "north-pole chart"), (a3, -1, "south-pole chart")]:
    for lat, col in zip(lats, cols):
        z = np.sin(np.radians(lat))
        rad = np.sqrt(1 - z * z) / (1 - sign * z)
        ax.plot(rad * np.cos(t), rad * np.sin(t), color=col, lw=1.8, label=f"{lat:+d}°" if lat else "equator")
    ax.set(xlim=(-2.6, 2.6), ylim=(-2.6, 2.6), aspect="equal", xticks=[], yticks=[])
    ax.set_title(name, fontsize=13)
a2.set_xlabel("a latitude circle of radius r …", fontsize=12)
a3.set_xlabel("… has radius 1/r here", fontsize=12)
handles, labels = a2.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower right", ncol=5, frameon=False, fontsize=11, bbox_to_anchor=(0.98, -0.01))
for ax in (a1, a2, a3):
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.savefig(f"{OUT}/blog-math-gdl-06-charts.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 3: tangent spaces, metric, geodesics
# On the unit sphere the tangent space at p is the plane of vectors perpendicular to p, and the
# Riemannian metric is the dot product of R^3 restricted to it. Geodesic distance: arccos(p . q).
def sphere_dist(p, q):
    return np.arccos(np.clip(p @ q, -1, 1))


# Shortest paths along a fine mesh of the sphere approach the great-circle distance from above.
pts = fibonacci_sphere(6000)
cosines = pts @ pts.T
nbrs = np.argsort(cosines, axis=1)[:, -11:-1]


def mesh_path(i, j):
    dist = {i: 0.0}
    heap = [(0.0, i)]
    while heap:
        d, k = heapq.heappop(heap)
        if k == j:
            return d
        if d > dist.get(k, np.inf):
            continue
        for m in nbrs[k]:
            nd = d + np.arccos(min(1.0, cosines[k, m]))
            if nd < dist.get(m, np.inf):
                dist[m] = nd
                heapq.heappush(heap, (nd, m))


rng = np.random.default_rng(3)                                  # each demo has its own generator
ratios = []
for _ in range(10):
    i, j = rng.integers(0, len(pts), 2)
    true = sphere_dist(pts[i], pts[j])
    ratios.append(mesh_path(i, j) / true)
assert 1 <= min(ratios) and max(ratios) < 1.1
# A geodesic only minimises length locally. The long way round a great circle is a geodesic, but
# pushing its middle sideways makes it shorter, while the same push lengthens the short way round.
def curve_length(C):
    return np.sum(sphere_dist_rows(C[:-1], C[1:]))


def sphere_dist_rows(A, B):
    return np.arccos(np.clip((A * B).sum(1), -1, 1))


def arc(theta_end, bump, n=2001):
    s = np.linspace(0, 1, n)
    th = s * theta_end
    lift = bump * np.sin(np.pi * s)                             # push the middle towards the pole
    return unit(np.c_[np.cos(th), np.sin(th), lift])


short, long_ = 2.0, 2 * np.pi - 2.0                            # two arcs of the equator between the same two points
assert curve_length(arc(short, 0.1)) > curve_length(arc(short, 0)) and \
       curve_length(arc(-long_, 0.1)) < curve_length(arc(-long_, 0))
print(f"demo 3 OK - mesh shortest paths within {100 * (max(ratios) - 1):.1f}% of arccos(p.q); "
      "the long great-circle arc is a geodesic that a small push shortens")

# ------------------------------------------------------------- demo 4: exponential and logarithmic maps
def exp_map(p, v):
    n = np.linalg.norm(v)
    return p if n < 1e-15 else np.cos(n) * p + np.sin(n) * v / n


def log_map(p, q):
    th = sphere_dist(p, q)
    w = q - np.cos(th) * p
    return np.zeros(3) if th < 1e-15 else th * w / np.linalg.norm(w)


rng = np.random.default_rng(4)
north = np.array([0.0, 0, 1])
for eps in (0.1, 0.01):
    assert np.allclose(exp_map(north, np.array([eps, 0, 0])), [np.sin(eps), 0, np.cos(eps)])   # the review's example
for _ in range(200):
    p = unit(rng.normal(size=3))
    e1, e2 = frame(p)
    v = rng.uniform(0, 3.1) * unit(rng.normal() * e1 + rng.normal() * e2)
    q = exp_map(p, v)
    assert abs(np.linalg.norm(q) - 1) < 1e-12 and abs(q @ p - np.cos(np.linalg.norm(v))) < 1e-12
    assert np.allclose(log_map(p, q), v, atol=1e-9)              # log undoes exp for |v| < pi
# Averaging on the sphere. The ordinary mean of points on a sphere lies inside it. The Frechet mean
# minimises the sum of squared geodesic distances; it is found by averaging in the tangent plane
# (log), stepping along the result (exp), and repeating.
centre = unit(np.array([0.2, 0.1, 1.0]))
e1, e2 = frame(centre)
offsets = np.r_[rng.normal(0, 0.15, size=(14, 2)), rng.normal(0, 0.15, size=(4, 2)) + [2.2, 0.0]]
cloud = np.array([exp_map(centre, a * e1 + b * e2) for a, b in offsets])
euclid = cloud.mean(0)
assert np.linalg.norm(euclid) < 0.97                             # inside the sphere
m = unit(euclid)
for it in range(100):
    step = np.mean([log_map(m, x) for x in cloud], axis=0)
    m = exp_map(m, step)
    if np.linalg.norm(step) < 1e-13:
        break
assert np.linalg.norm(np.mean([log_map(m, x) for x in cloud], axis=0)) < 1e-12   # the tangent average is 0
cost = lambda c: np.sum([sphere_dist(c, x) ** 2 for x in cloud])
FRECHET_GAP = np.degrees(sphere_dist(m, unit(euclid)))
assert cost(m) < cost(unit(euclid)) and FRECHET_GAP > 5
grid = fibonacci_sphere(200_000)                                 # and no point anywhere does better: it is the global minimiser
grid_cost = sum(np.arccos(np.clip(grid @ x, -1, 1)) ** 2 for x in cloud)
assert grid_cost.min() >= cost(m) - 1e-9 and np.degrees(sphere_dist(grid[grid_cost.argmin()], m)) < 0.5
for _ in range(200):                                             # no nearby point does better
    assert cost(m) <= cost(exp_map(m, 0.05 * unit(rng.normal() * frame(m)[0] + rng.normal() * frame(m)[1])))
print(f"demo 4 OK - exp/log round trips; ordinary mean has norm {np.linalg.norm(euclid):.3f}; "
      f"Frechet mean found in {it + 1} steps, {FRECHET_GAP:.1f} degrees from the projected ordinary mean")

# Fig. 3: exp and log at a point, and the two means.
fig = plt.figure(figsize=(12, 4.8), constrained_layout=True)
ax = fig.add_subplot(1, 2, 1, projection="3d")
uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20))
ax.plot_wireframe(np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv), color=GREY, lw=0.4, alpha=0.5)
p0 = unit(np.array([0.3, -0.4, 0.85]))
f1, f2 = frame(p0)
sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * 0.6
plane = p0 + sq[:, :1] * f1 + sq[:, 1:] * f2
ax.plot(*plane.T, color=BLUE, lw=1)
ax.plot_trisurf(*plane[:4].T, color=BLUE, alpha=0.08)
v0 = 1.0 * f1
ax.quiver(*p0, *v0, color=BLUE, lw=2.2, arrow_length_ratio=0.12)
geo = np.array([exp_map(p0, s * v0) for s in np.linspace(0, 1, 50)])
ax.plot(*geo.T, color=RED, lw=2.5)
q0 = geo[-1]
ax.scatter(*p0, color=INK, s=30)
ax.scatter(*q0, color=RED, s=30)
ax.text(*(p0 + 0.08 * p0), "p", fontsize=14)
ax.text(*(p0 + v0 + 0.05), "v", color=BLUE, fontsize=14)
ax.text(*(q0 * 1.12), r"$\exp_p(v)$", color=RED, fontsize=14)
ax.set_box_aspect((1, 1, 1))
ax.view_init(18, -60)
ax.set_axis_off()
ax.set_title("Follow the geodesic for length |v|", fontsize=14)
ax2 = fig.add_subplot(1, 2, 2)
toplane = lambda X: np.array([[x @ e1, x @ e2] for x in np.atleast_2d(X)])
L = np.array([log_map(m, x) for x in cloud])
fm1, fm2 = frame(m)
Lp = np.c_[L @ fm1, L @ fm2]
ax2.scatter(*Lp.T, color=INK, s=22, label="data, drawn in the tangent plane at the Fréchet mean")
for name, point, col, mk in [("Fréchet mean", m, RED, "*"), ("ordinary mean, pushed to the sphere", unit(euclid), BLUE, "D")]:
    lp = log_map(m, point)
    ax2.plot([lp @ fm1], [lp @ fm2], mk, color=col, ms=14 if mk == "*" else 9, label=name)
ax2.set(aspect="equal", xlabel="tangent coordinate 1", ylabel="tangent coordinate 2")
ax2.legend(frameon=False, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.savefig(f"{OUT}/blog-math-gdl-06-exp-mean.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 5: gauges
# To convolve at p you need coordinates on the tangent plane: a gauge w(u) = u1 e1 + u2 e2. A filter
# psi on R^2 reads the signal at exp_p(w(u)). Turning the gauge by an angle a changes what an
# anisotropic filter sees; an isotropic filter does not notice.
signal = lambda X: np.sin(3 * X[..., 0]) + X[..., 1] * X[..., 2]
p = unit(np.array([0.4, 0.3, 0.8]))
g1, g2 = frame(p)
rr, aa = np.meshgrid(np.linspace(0, 0.5, 120)[1:], np.linspace(0, 2 * np.pi, 240, endpoint=False))
U = np.stack([rr * np.cos(aa), rr * np.sin(aa)], -1)
dA = rr * (0.5 / 119) * (2 * np.pi / 240)                       # polar area element


def convolve(psi, a, vector=False):
    c, s = np.cos(a), np.sin(a)
    e1a, e2a = c * g1 + s * g2, -s * g1 + c * g2                 # the gauge turned by a
    V = U[..., :1] * e1a + U[..., 1:] * e2a
    n = np.linalg.norm(V, axis=-1, keepdims=True)
    X = np.cos(n) * p + np.sin(n) * V / n                        # exp_p of each tangent vector
    if vector:                                                   # a tangent-vector output: coefficients in the gauge
        coef = (psi(U) * signal(X)[..., None] * dA[..., None]).sum((0, 1))
        return coef[0] * e1a + coef[1] * e2a
    return np.sum(psi(U) * signal(X) * dA)


gauss = lambda U: np.exp(-(U**2).sum(-1) / 0.05)
edge = lambda U: U[..., 0] * gauss(U)                           # an anisotropic filter: it prefers direction u1
grad = lambda U: U * gauss(U)[..., None]                         # a filter with a vector output
angles = np.radians([0, 30, 90, 180])
iso = [convolve(gauss, a) for a in angles]
aniso = [convolve(edge, a) for a in angles]
vec = [convolve(grad, a, vector=True) for a in angles]
assert np.ptp(iso) < 1e-10 * abs(iso[0])                          # isotropic: the same in every gauge
assert np.ptp(aniso) > 0.5 * max(np.abs(aniso))                    # anisotropic: depends on the gauge
assert abs(aniso[3] + aniso[0]) < 1e-10                            # turning the gauge by 180 degrees flips the sign
assert max(np.linalg.norm(w - vec[0]) for w in vec) < 1e-10        # vector output: the same tangent vector in every gauge
# There is no way to pick a gauge smoothly over the whole sphere: its first axis would be a wind
# field with no calm point, which demo 1 (Poincare-Hopf) rules out.
GAUGE = {"iso": iso, "aniso": aniso}
print(f"demo 5 OK - isotropic filter: {iso[0]:.4f} in every gauge; anisotropic: "
      + ", ".join(f"{np.degrees(a):.0f}° {v:+.4f}" for a, v in zip(angles, aniso))
      + "; vector-valued filter gives the same tangent vector in every gauge")

# Fig. 4: the same anisotropic filter in two gauges.
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.15]})
xx, yy = np.meshgrid(np.linspace(-0.5, 0.5, 161), np.linspace(-0.5, 0.5, 161))
P2 = np.stack([xx, yy], -1)
n2 = np.linalg.norm(P2, axis=-1, keepdims=True) + 1e-12
Vt = P2[..., :1] * g1 + P2[..., 1:] * g2
Xs = np.cos(n2) * p + np.sin(n2) * Vt / n2
field_img = signal(Xs)
for ax, a, label in [(axes[0], 0, "gauge ω"), (axes[1], np.radians(90), "gauge ω′ = ω turned by 90°")]:
    ax.imshow(field_img, extent=(-0.5, 0.5, -0.5, 0.5), origin="lower", cmap="Greys", alpha=0.85)
    c, s_ = np.cos(a), np.sin(a)
    ax.arrow(0, 0, 0.3 * c, 0.3 * s_, color=RED, width=0.012, length_includes_head=True)
    ax.arrow(0, 0, -0.3 * s_, 0.3 * c, color=BLUE, width=0.012, length_includes_head=True)
    ax.text(0.33 * c - 0.02, 0.33 * s_ + 0.03, "u₁", color=RED, fontsize=14)
    ax.text(-0.33 * s_ - 0.06, 0.33 * c + 0.02, "u₂", color=BLUE, fontsize=14)
    ax.add_patch(plt.Circle((0, 0), 0.3, fill=False, ls="--", color=INK, lw=1))
    ax.set(xticks=[], yticks=[], title=label)
sweep = np.radians(np.arange(0, 361, 10))
iso_s = np.array([convolve(gauss, a) for a in sweep])
aniso_s = np.array([convolve(edge, a) for a in sweep])
axes[2].plot(np.degrees(sweep), iso_s / np.abs(iso_s).max(), color=GREY, lw=2.2, label="isotropic filter")
axes[2].plot(np.degrees(sweep), aniso_s / np.abs(aniso_s).max(), color=RED, lw=2.2, label="edge filter")
axes[2].axhline(0, color=INK, lw=0.6)
axes[2].set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], xlabel="gauge turned by (degrees)", ylim=(-1.15, 1.35))
axes[2].legend(frameon=False, fontsize=11, loc="upper center", ncol=2)
axes[2].set_title("output at p (scaled to max 1)", fontsize=13)
fig.savefig(f"{OUT}/blog-math-gdl-06-gauge.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 6: product manifolds
# On S^2 x S^1 with the product metric, the shortest path between (p1, a1) and (p2, a2) has length
# sqrt(d_S2(p1, p2)^2 + d_S1(a1, a2)^2). Any path is at least that long (Minkowski's inequality), and
# minimising a discretised path's length gets there.
rng = np.random.default_rng(66)
p1, p2 = unit(np.array([1.0, 0.2, 0.1])), unit(np.array([-0.3, 0.9, 0.5]))
a1, a2 = 0.3, 2.0
D1, D2 = sphere_dist(p1, p2), abs(a2 - a1)
target = np.hypot(D1, D2)
K = 40


def path_length(z):
    Z = z.reshape(K, 4)
    S = np.vstack([p1, unit(Z[:, :3]), p2])
    A = np.r_[a1, Z[:, 3], a2]
    return np.sum(np.hypot(sphere_dist_rows(S[:-1], S[1:]), np.diff(A)))


z0 = np.c_[rng.normal(size=(K, 3)) * 0.3 + (p1 + p2) / 2, np.linspace(a1, a2, K + 2)[1:-1] + rng.normal(0, 0.5, K)].ravel()
assert path_length(z0) > target
best = minimize(path_length, z0, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 10**6})
PRODUCT = (path_length(z0), best.fun, target)
assert target - 1e-9 <= best.fun < target * 1.001                 # the review says these usually differ; they do not
for _ in range(50):                                               # random paths are never shorter
    z = np.c_[rng.normal(size=(K, 3)), rng.uniform(-3, 3, K)].ravel()
    assert path_length(z) >= target
print(f"demo 6 OK - S2 x S1: random path {PRODUCT[0]:.3f}, optimised {PRODUCT[1]:.4f}, "
      f"sqrt(d1^2 + d2^2) = {PRODUCT[2]:.4f}")
print("all demos OK")

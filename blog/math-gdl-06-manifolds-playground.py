import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium", app_title="Math for GDL, Part 6 · Playground")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Math for GDL, Part 6 · Playground

    This page runs Python in your browser. It is the interactive companion to
    [Flat Maps of Curved Worlds](../math-gdl-06-manifolds.html), which follows §4.3 of
    Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
    ([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

    Each section starts with a green box. It lists the claims from the post that were just
    checked with an `assert`. The controls under it let you break things on purpose.
    Predict what will happen first, then move the control.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.spatial import cKDTree

    plt.rcParams.update({"font.size": 12})
    BLUE, RED, GREEN, GREY, INK = "#1d4ed8", "#b91c1c", "#15803d", "#6b7280", "#111827"


    def checks(*lines):
        """Green box listing claims whose asserts just passed."""
        return mo.callout(mo.md("\n".join(f"- ✓ {line}" for line in lines)), kind="success")


    def unit(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


    def frame(p):
        h = np.array([1.0, 0, 0]) if abs(p[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = unit(h - (h @ p) * p)
        return e1, np.cross(p, e1)


    def fibonacci_sphere(n):
        i = np.arange(n) + 0.5
        z = 1 - 2 * i / n
        th = np.pi * (1 + 5**0.5) * i
        r = np.sqrt(1 - z * z)
        return np.c_[r * np.cos(th), r * np.sin(th), z]


    def sphere_dist(p, q):
        return np.arccos(np.clip(np.sum(p * q, -1), -1, 1))


    def exp_map(p, v):
        n = np.linalg.norm(v)
        return p if n < 1e-15 else np.cos(n) * p + np.sin(n) * v / n


    def log_map(p, q):
        th = sphere_dist(p, q)
        w = q - np.cos(th) * p
        return np.zeros(3) if th < 1e-15 else th * w / np.linalg.norm(w)
    return (BLUE, GREEN, GREY, INK, RED, cKDTree, checks, exp_map, fibonacci_sphere, frame, log_map, mo, np, plt,
            sphere_dist, unit)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Calm points on a windy globe

    Mix a uniform flow, a stretch and a spin. Every calm point (a zero of the wind) is found by
    Newton's method, and its index is how many times the wind turns around it. The map shows
    longitude across and latitude up.
    """)
    return


@app.cell
def _(mo):
    flow = mo.ui.slider(-1, 1, step=0.05, value=0.35, label="Uniform flow", show_value=True)
    stretch = mo.ui.slider(-1, 1, step=0.05, value=1.0, label="Stretch", show_value=True)
    spin = mo.ui.slider(-1, 1, step=0.05, value=0.3, label="Spin", show_value=True)
    mo.hstack([flow, stretch, spin], justify="start", gap=2)
    return flow, spin, stretch


@app.cell
def _(cKDTree, fibonacci_sphere, frame, np, unit):
    FLOW = np.array([0.3, -0.5, 0.8])
    STRETCH = np.diag([1.0, 0.2, -0.9])
    SPIN = unit(np.array([0.2, 0.9, 0.4]))


    def wind(P, t, s, r):
        W = t * FLOW + s * P @ STRETCH
        W = W - (W * P).sum(-1, keepdims=True) * P
        return W + r * np.cross(SPIN, P)


    _P = fibonacci_sphere(4000)
    _NEAR = cKDTree(_P).query(_P, k=13)[1][:, 1:]


    def calm_points(t, s, r):
        speed = np.linalg.norm(wind(_P, t, s, r), axis=1)
        start = (speed <= speed[_NEAR].min(1)) | (speed <= np.quantile(speed, 0.02))
        found = []
        for i in np.where(start)[0]:
            p = _P[i].copy()
            for _ in range(40):
                e1, e2 = frame(p)
                F = lambda u: (lambda v: np.array([v @ e1, v @ e2]))(wind(unit(p + u[0] * e1 + u[1] * e2)[None], t, s, r)[0])
                F0, h = F(np.zeros(2)), 1e-7
                J = np.c_[(F(np.array([h, 0])) - F0) / h, (F(np.array([0, h])) - F0) / h]
                if abs(np.linalg.det(J)) < 1e-300:
                    break
                du = -np.linalg.solve(J, F0)
                p = unit(p + du[0] * e1 + du[1] * e2)
                if np.linalg.norm(du) < 1e-14:
                    break
            if np.linalg.norm(wind(p[None], t, s, r)) < 1e-9 and all(np.linalg.norm(p - q) > 1e-6 for q, _ in found):
                e1, e2 = frame(p)
                phi = np.linspace(0, 2 * np.pi, 361)
                ring = np.cos(1e-3) * p + np.sin(1e-3) * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
                V = wind(ring, t, s, r)
                ang = np.unwrap(np.arctan2(V @ e2, V @ e1))
                found.append((p, int(round((ang[-1] - ang[0]) / (2 * np.pi)))))
        return found


    assert sum(i for _, i in calm_points(0.35, 1, 0.3)) == 2
    return calm_points, wind


@app.cell
def _(GREEN, INK, RED, calm_points, checks, flow, mo, np, plt, spin, stretch, wind):
    _t, _s, _r = flow.value, stretch.value, spin.value
    _calm = calm_points(_t, _s, _r) if max(abs(_t), abs(_s), abs(_r)) > 0 else []
    _lon, _lat = np.meshgrid(np.linspace(-np.pi, np.pi, 37)[:-1] + np.pi / 36, np.linspace(-1.4, 1.4, 15))
    _P = np.stack([np.cos(_lat) * np.cos(_lon), np.cos(_lat) * np.sin(_lon), np.sin(_lat)], -1).reshape(-1, 3)
    _W = wind(_P, _t, _s, _r)
    _east = np.stack([-np.sin(_lon), np.cos(_lon), 0 * _lon], -1).reshape(-1, 3)
    _north = np.cross(_P, _east)
    _fig, _ax = plt.subplots(figsize=(10, 4.6), constrained_layout=True)
    _ax.quiver(np.degrees(_lon).ravel(), np.degrees(_lat).ravel(), (_W * _east).sum(1), (_W * _north).sum(1),
               color=INK, width=0.0025)
    for _p, _i in _calm:
        _x, _y = np.degrees(np.arctan2(_p[1], _p[0])), np.degrees(np.arcsin(np.clip(_p[2], -1, 1)))
        _ax.plot(_x, _y, "o", ms=12, color=GREEN if _i > 0 else RED, mec="white")
        _ax.annotate(f"{_i:+d}", (_x, _y), xytext=(8, 6), textcoords="offset points", color=GREEN if _i > 0 else RED,
                     fontsize=13, weight="bold")
    _ax.set(xlim=(-180, 180), ylim=(-90, 90), xticks=range(-180, 181, 90), yticks=[-90, 0, 90],
            xlabel="longitude (degrees)", ylabel="latitude (degrees)")
    _total = sum(i for _, i in _calm)
    if _calm:
        assert _total == 2
    mo.vstack([
        checks(f"{len(_calm)} calm points with indices {sorted(i for _, i in _calm)}: total {_total}, "
               "the Euler characteristic of the sphere (Poincaré–Hopf).") if _calm else
        mo.callout(mo.md("No wind at all: every point is calm. Move a slider."), kind="neutral"),
        _fig,
        mo.callout(mo.md("**Try it.** Set *Stretch* to 1 and slide *Uniform flow* from 0 up. Watch two calm points "
                         "meet and vanish. Which indices did they have?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Two charts of the sphere

    Pick a point by latitude and longitude. Stereographic projection from each pole gives it two
    sets of coordinates, and the transition map $u \mapsto u/\|u\|^2$ converts one into the other.
    """)
    return


@app.cell
def _(mo):
    lat = mo.ui.slider(-89, 89, value=30, label="Latitude", show_value=True)
    lon = mo.ui.slider(-180, 180, value=45, label="Longitude", show_value=True)
    mo.hstack([lat, lon], justify="start", gap=2)
    return lat, lon


@app.cell
def _(checks, lat, lon, mo, np):
    _a, _b = np.radians(lat.value), np.radians(lon.value)
    _p = np.array([np.cos(_a) * np.cos(_b), np.cos(_a) * np.sin(_b), np.sin(_a)])
    _uN = _p[:2] / (1 - _p[2])
    _uS = _p[:2] / (1 + _p[2])
    assert np.allclose(_uS, _uN / (_uN @ _uN))
    mo.vstack([
        checks("South-chart coordinates = north-chart coordinates divided by their squared length."),
        mo.md(f"North chart: ({_uN[0]:.3f}, {_uN[1]:.3f}), length {np.linalg.norm(_uN):.3f}.  \n"
              f"South chart: ({_uS[0]:.3f}, {_uS[1]:.3f}), length {np.linalg.norm(_uS):.3f}."),
        mo.callout(mo.md("**Try it.** Push the latitude towards +89°. What happens to the north-chart coordinates, "
                         "and why does the sphere need a second chart?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · A geodesic need not be the shortest path

    Two points on the equator, 2 radians apart, split it into a short arc and a long arc. Push the
    middle of either arc towards the north pole and compare lengths.
    """)
    return


@app.cell
def _(mo):
    push = mo.ui.slider(-0.5, 0.5, step=0.02, value=0.1, label="Push towards the pole", show_value=True)
    push
    return (push,)


@app.cell
def _(checks, mo, np, push, sphere_dist, unit):
    def _arc(theta_end, bump, n=2001):
        s = np.linspace(0, 1, n)
        return unit(np.c_[np.cos(s * theta_end), np.sin(s * theta_end), bump * np.sin(np.pi * s)])


    _len = lambda C: np.sum(sphere_dist(C[:-1], C[1:]))
    _short0, _short = _len(_arc(2.0, 0)), _len(_arc(2.0, push.value))
    _long0, _long = _len(_arc(2.0 - 2 * np.pi, 0)), _len(_arc(2.0 - 2 * np.pi, push.value))
    if push.value != 0:
        assert _short > _short0 and _long < _long0
    mo.vstack([
        checks("Any push lengthens the short arc and shortens the long arc." if push.value != 0 else
               "With no push both arcs are great-circle arcs: 2 and 2π − 2."),
        mo.md(f"Short arc: {_short0:.4f} → **{_short:.4f}**.  \nLong arc: {_long0:.4f} → **{_long:.4f}**."),
        mo.callout(mo.md("**Try it.** Both arcs are geodesics. Which of them is a shortest path, and what does the "
                         "long arc's behaviour say about the word *locally* in the definition?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Averaging on a sphere

    Fourteen points near one spot and four points some distance away. The ordinary mean falls
    inside the sphere; the Fréchet mean is found by averaging in the tangent plane (log) and
    stepping back onto the sphere (exp). Move the far cluster.
    """)
    return


@app.cell
def _(mo):
    far = mo.ui.slider(0, 2.6, step=0.1, value=2.2, label="Distance of the far cluster (radians)", show_value=True)
    far
    return (far,)


@app.cell
def _(checks, exp_map, far, frame, log_map, mo, np, sphere_dist, unit):
    _rng = np.random.default_rng(4)
    _c = unit(np.array([0.2, 0.1, 1.0]))
    _e1, _e2 = frame(_c)
    _off = np.r_[_rng.normal(0, 0.15, size=(14, 2)), _rng.normal(0, 0.15, size=(4, 2)) + [far.value, 0.0]]
    _X = np.array([exp_map(_c, a * _e1 + b * _e2) for a, b in _off])
    _euclid = _X.mean(0)
    _m = unit(_euclid)
    for _ in range(300):
        _step = np.mean([log_map(_m, x) for x in _X], axis=0)
        _m = exp_map(_m, _step)
        if np.linalg.norm(_step) < 1e-13:
            break
    assert np.linalg.norm(np.mean([log_map(_m, x) for x in _X], axis=0)) < 1e-10
    _cost = lambda c: np.sum(sphere_dist(c[None], _X) ** 2)
    assert _cost(_m) <= _cost(unit(_euclid)) + 1e-12
    mo.vstack([
        checks("The Fréchet mean's tangent-plane average is zero, and its sum of squared geodesic distances is no "
               "larger than the projected ordinary mean's."),
        mo.md(f"Ordinary mean: length {np.linalg.norm(_euclid):.3f} (inside the sphere).  \n"
              f"Gap between the Fréchet mean and the ordinary mean pushed to the sphere: "
              f"**{np.degrees(sphere_dist(_m, unit(_euclid))):.2f}°**."),
        mo.callout(mo.md("**Try it.** Bring the far cluster in to 0.5. How does the gap scale with the spread of the "
                         "data?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Turning the gauge

    A signal near a point $p$ of the sphere, read through a filter laid on the tangent plane with a
    chosen set of axes (a gauge). Turn the gauge and compare filters.
    """)
    return


@app.cell
def _(mo):
    gauge = mo.ui.slider(0, 360, step=5, value=0, label="Gauge turned by (degrees)", show_value=True)
    gauge
    return (gauge,)


@app.cell
def _(checks, frame, gauge, mo, np, unit):
    _signal = lambda X: np.sin(3 * X[..., 0]) + X[..., 1] * X[..., 2]
    _p = unit(np.array([0.4, 0.3, 0.8]))
    _g1, _g2 = frame(_p)
    _rr, _aa = np.meshgrid(np.linspace(0, 0.5, 80)[1:], np.linspace(0, 2 * np.pi, 160, endpoint=False))
    _U = np.stack([_rr * np.cos(_aa), _rr * np.sin(_aa)], -1)
    _dA = _rr * (0.5 / 79) * (2 * np.pi / 160)
    _gauss = lambda U: np.exp(-(U**2).sum(-1) / 0.05)


    def _read(a):
        c, s = np.cos(a), np.sin(a)
        e1a, e2a = c * _g1 + s * _g2, -s * _g1 + c * _g2
        V = _U[..., :1] * e1a + _U[..., 1:] * e2a
        n = np.linalg.norm(V, axis=-1, keepdims=True)
        f = _signal(np.cos(n) * _p + np.sin(n) * V / n)
        iso = np.sum(_gauss(_U) * f * _dA)
        edge = np.sum(_U[..., 0] * _gauss(_U) * f * _dA)
        coef = (_U * _gauss(_U)[..., None] * f[..., None] * _dA[..., None]).sum((0, 1))
        return iso, edge, coef, coef[0] * e1a + coef[1] * e2a


    _iso0, _edge0, _, _vec0 = _read(0.0)
    _iso, _edge, _coef, _vec = _read(np.radians(gauge.value))
    assert abs(_iso - _iso0) < 1e-10 and np.linalg.norm(_vec - _vec0) < 1e-10
    mo.vstack([
        checks("The isotropic filter's output does not depend on the gauge.",
               "The vector-valued filter's coordinates change, but they describe the same tangent vector."),
        mo.md(f"Isotropic filter: {_iso:.4f}.  \nEdge filter: **{_edge:+.5f}** (at 0°: {_edge0:+.5f}).  \n"
              f"Vector filter coordinates: ({_coef[0]:+.5f}, {_coef[1]:+.5f}); as a tangent vector in ℝ³: "
              f"({_vec[0]:+.5f}, {_vec[1]:+.5f}, {_vec[2]:+.5f})."),
        mo.callout(mo.md("**Try it.** At which gauge angles does the edge filter give exactly its 0° output again? "
                         "What would a filter that is symmetric under a half turn do?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Distances on a product

    On the sphere times a circle, a path moves on both at once. Its length is at least
    $\sqrt{d_{S^2}^2 + d_{S^1}^2}$, the distance from Proposition 2. Random paths show how far above
    that bound they land.
    """)
    return


@app.cell
def _(mo):
    pieces = mo.ui.slider(1, 80, value=40, label="Pieces per random path", show_value=True)
    pieces
    return (pieces,)


@app.cell
def _(BLUE, INK, checks, mo, np, pieces, plt, sphere_dist, unit):
    _rng = np.random.default_rng(66)
    _p1, _p2 = unit(np.array([1.0, 0.2, 0.1])), unit(np.array([-0.3, 0.9, 0.5]))
    _a1, _a2 = 0.3, 2.0
    _target = np.hypot(sphere_dist(_p1, _p2), abs(_a2 - _a1))
    _K = pieces.value - 1


    def _length(S, A):
        return np.sum(np.hypot(sphere_dist(S[:-1], S[1:]), np.diff(A)))


    _lengths = []
    for _ in range(300):
        _S = np.vstack([_p1, unit(_rng.normal(size=(_K, 3)) * 0.4 + (_p1 + _p2) / 2), _p2]) if _K else np.vstack([_p1, _p2])
        _A = np.r_[_a1, np.linspace(_a1, _a2, _K + 2)[1:-1] + _rng.normal(0, 0.2, _K), _a2]
        _lengths.append(_length(_S, _A))
    assert min(_lengths) >= _target - 1e-12
    _fig, _ax = plt.subplots(figsize=(9, 3.2), constrained_layout=True)
    _ax.hist(_lengths, bins=40, color=BLUE, alpha=0.7)
    _ax.axvline(_target, color=INK, lw=2)
    _ax.annotate("√(d₁² + d₂²)", (_target, 0), xytext=(6, 60), textcoords="offset points")
    _ax.set(xlabel="path length", yticks=[])
    mo.vstack([
        checks(f"All 300 random paths are at least {_target:.4f} long, the product distance."),
        _fig,
        mo.callout(mo.md("**Try it.** Set the slider to 1: the path is a single piece. Why is its length exactly the "
                         "bound?"), kind="info"),
    ])
    return


@app.cell
def _(mo):
    # Each question: the prompt, four options, the index of the right one, and a note per option.
    # The note on the right option is the full explanation; the others say why that pick is wrong.
    QUIZ = [
        {
            "q": "A CNN for global weather data needs a local *up* and *right* at every point of the sphere to orient its filters. Why can't you just use east and north everywhere?",
            "options": [
                "East and north are not perpendicular near the poles.",
                "Any continuous choice of direction is a vector field on the sphere, and every such field vanishes somewhere; east breaks down at the poles.",
                "The sphere has no tangent spaces at the poles.",
                "East and north are fine; standard CNNs already work on spheres.",
            ],
            "answer": 1,
            "notes": [
                "Where they are defined, east and north are perpendicular. The problem is that they are not defined everywhere.",
                "A continuous *east* would be a wind field with no calm point, and Poincaré–Hopf (χ = 2) rules that out. Any continuous choice fails at some point, and longitude lines fail at both poles. Gauge-equivariant networks avoid relying on the choice (Cohen et al. 2019).",
                "Every point of a smooth manifold, the poles included, has a tangent space. What is missing is a consistent way to pick axes in all of them at once.",
                "A filter oriented by east and north has a seam at the poles, so its output there is not well defined.",
            ],
        },
        {
            "q": "On which of these surfaces can the wind blow everywhere at once, with no calm point?",
            "options": [
                "The sphere.",
                "The torus (the surface of a doughnut).",
                "A sphere with two handles.",
                "None: every closed surface has a calm point.",
            ],
            "answer": 1,
            "notes": [
                "χ(sphere) = 2, so the indices of any wind's calm points add up to 2 and there must be at least one.",
                "χ(torus) = 0, so Poincaré–Hopf allows no calm points at all, and a wind that blows around the hole, along the tube, achieves it. The notebook checks that this field never vanishes.",
                "Its Euler characteristic is −2, not 0, so any wind on it has calm points with indices adding up to −2.",
                "The torus is a counterexample. Calm points are forced exactly when χ is not zero.",
            ],
        },
        {
            "q": "You average a batch of unit-length embeddings and normalise the result back to length 1. How does that compare with the Fréchet mean on the sphere?",
            "options": [
                "They are always the same point.",
                "The normalised average is always farther from every data point.",
                "They usually differ; the gap is tiny for tightly clustered data and grows as the data spreads out.",
                "The Fréchet mean does not exist on a sphere.",
            ],
            "answer": 2,
            "notes": [
                "Section 4 shows a gap of over 11 degrees for spread-out data.",
                "No: it is closer to some data points and farther from others, and for tight clusters it is almost the same point as the Fréchet mean.",
                "The normalised average minimises the sum of squared straight-line (chord) distances, the Fréchet mean the sum of squared geodesic distances. They agree when the data is symmetric about the mean; otherwise they differ, by a fraction of a degree for tight clusters and by many degrees for spread-out data (section 4).",
                "On the sphere it always exists, and it is unique when the data lies in a small enough region; section 4 computes it by alternating log and exp (Pennec 2006).",
            ],
        },
        {
            "q": "A graph convolution on a mesh weights each neighbour only by its distance from the centre (an isotropic kernel). What can it not do?",
            "options": [
                "Handle meshes with different numbers of neighbours per vertex.",
                "Tell apart patterns that differ only by orientation, such as an edge running one way or the other.",
                "Use more than one layer.",
                "Work on curved surfaces.",
            ],
            "answer": 1,
            "notes": [
                "Isotropic kernels handle varying neighbourhoods easily; that is part of their appeal.",
                "An isotropic kernel sees every direction the same way, so an edge and the same edge turned by 90° look alike. Proposition 1 says this is forced if scalar features must be gauge independent. Gauge-equivariant mesh CNNs restore oriented kernels by letting features turn with the gauge (de Haan et al. 2021).",
                "Depth is not limited by the kernel's symmetry.",
                "Isotropic kernels are actually the easy case on curved surfaces, since they need no choice of axes.",
            ],
        },
        {
            "q": "The review calls the product distance √(d₁² + d₂²) a modelling choice that does not generally equal the geodesic distance of the product manifold. What is actually true?",
            "options": [
                "The review is right: the geodesic distance is usually smaller.",
                "The geodesic distance is d₁ + d₂.",
                "With the product metric, and shortest paths in each factor, the geodesic distance is exactly √(d₁² + d₂²).",
                "Products of manifolds have no geodesic distance.",
            ],
            "answer": 2,
            "notes": [
                "No path is shorter than √(d₁² + d₂²): Minkowski's inequality gives the lower bound, and section 6 never finds a shorter random path.",
                "d₁ + d₂ is the length of walking first in one factor and then in the other, which is longer than moving in both at once.",
                "Minkowski's inequality gives L ≥ √(L₁² + L₂²) ≥ √(d₁² + d₂²) for every path, and moving along shortest paths in both factors at constant speed reaches it (Proposition 2). The notebook's optimised path on S² × S¹ matches the formula to four decimals.",
                "A product of Riemannian manifolds is a Riemannian manifold, with lengths and distances like any other.",
            ],
        },
        {
            "q": "On the unit sphere, you compute q = exp_p(v) with |v| = 3π/2, then log_p(q). What do you get back?",
            "options": [
                "v itself.",
                "The zero vector.",
                "A vector of length π/2 pointing in the direction opposite to v.",
                "Nothing: log_p is undefined at q.",
            ],
            "answer": 2,
            "notes": [
                "log_p returns the shortest way back, and after 3π/2 the shortest way is the other direction.",
                "q is a quarter turn away from p, not at p.",
                "Going 3π/2 along a great circle ends a quarter turn short of a full loop, so q is π/2 away from p, reached most quickly by going the other way. log_p returns that shorter tangent vector: length π/2, direction −v. That is why log undoes exp only for |v| < π.",
                "log_p is undefined only at the point opposite p, which is π away. Here q is π/2 away.",
            ],
        },
    ]
    quiz = mo.ui.array([mo.ui.radio(options=item["options"], value=None) for item in QUIZ])
    return QUIZ, quiz


@app.cell(hide_code=True)
def _(QUIZ, mo, quiz):
    _blocks, _right, _answered = [], 0, 0
    for _i, (_item, _radio) in enumerate(zip(QUIZ, quiz.elements), 1):
        _pick = _radio.value
        if _pick is None:
            _feedback = mo.md("")
        else:
            _answered += 1
            _k = _item["options"].index(_pick)
            if _k == _item["answer"]:
                _right += 1
                _feedback = mo.callout(mo.md("**Right.** " + _item["notes"][_k]), kind="success")
            else:
                _feedback = mo.callout(mo.md("**Not quite.** " + _item["notes"][_k] + " Try another option."),
                                       kind="warn")
        _blocks.append(mo.vstack([mo.md(f"**{_i}.** {_item['q']}"), _radio, _feedback], gap=0.5))
    mo.vstack([
        mo.md("## Check yourself\n\nSix multiple-choice questions. Some go beyond the page and ask "
              "where the clean math meets real networks. Pick an answer to see feedback; "
              "you can change your pick as often as you like."),
        *_blocks,
        mo.callout(mo.md(f"**Score: {_right} of {len(QUIZ)}** ({_answered} answered)."),
                   kind="success" if _right == len(QUIZ) else "neutral"),
    ], gap=1.5)
    return


if __name__ == "__main__":
    app.run()

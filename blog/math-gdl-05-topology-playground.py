import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium", app_title="Math for GDL, Part 5 · Playground")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Math for GDL, Part 5 · Playground

    This page runs Python in your browser. It is the interactive companion to
    [Shape Without Distance](../math-gdl-05-topology.html), which follows §4.1, §4.2 and §4.4 of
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
    from itertools import chain, combinations

    plt.rcParams.update({"font.size": 12})
    BLUE, RED, GREY, INK = "#1d4ed8", "#b91c1c", "#6b7280", "#111827"


    def checks(*lines):
        """Green box listing claims whose asserts just passed."""
        return mo.callout(mo.md("\n".join(f"- ✓ {line}" for line in lines)), kind="success")


    def verdict(passed, yes, no):
        return mo.callout(mo.md(yes if passed else no), kind="success" if passed else "danger")


    def sq_dists(A, B):
        return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)
    return BLUE, GREY, INK, RED, chain, checks, combinations, mo, np, plt, sq_dists, verdict


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · The opening puzzle: one number per rotation

    A letter drawn with soft edges on a 32 × 32 grid, rotated every half degree: 720 points in
    $\mathbb{R}^{1024}$. Pick a letter and a one-number encoder. Bisection then looks for two
    opposite rotations, $\theta$ and $\theta + 180°$, that get the same code.
    """)
    return


@app.cell
def _(np):
    N = 32
    _g = (np.arange(N) + 0.5) / N * 2 - 1
    GX, GY = np.meshgrid(_g, -_g)
    EDGE = 0.05
    LETTERS = {
        "F (no symmetry)": [(-0.45, -0.2, -0.7, 0.7), (-0.45, 0.45, 0.45, 0.7), (-0.45, 0.25, -0.05, 0.2)],
        "H (looks the same after 180°)": [(-0.5, -0.25, -0.7, 0.7), (0.25, 0.5, -0.7, 0.7), (-0.5, 0.5, -0.125, 0.125)],
    }


    def letter(strokes, theta, scale=1.0):
        c, s = np.cos(theta), np.sin(theta)
        x, y = (c * GX + s * GY) / scale, (-s * GX + c * GY) / scale
        sig = lambda z: 1 / (1 + np.exp(-z))
        ink = [sig((x - x0) / EDGE) * sig((x1 - x) / EDGE) * sig((y - y0) / EDGE) * sig((y1 - y) / EDGE)
               for x0, x1, y0, y1 in strokes]
        return 1 - np.prod([1 - k for k in ink], axis=0)


    ANGLES = np.arange(720) * np.pi / 360
    return ANGLES, LETTERS, N, letter


@app.cell
def _(LETTERS, mo):
    letter_pick = mo.ui.dropdown(options=list(LETTERS), value="F (no symmetry)", label="Letter")
    encoder_pick = mo.ui.dropdown(options=["first principal component", "random linear", "random nonlinear"],
                                  value="first principal component", label="Encoder")
    seed = mo.ui.slider(0, 50, value=0, label="Random encoder seed", show_value=True)
    mo.hstack([letter_pick, encoder_pick, seed], justify="start", gap=2)
    return encoder_pick, letter_pick, seed


@app.cell
def _(ANGLES, LETTERS, N, letter, letter_pick, np, sq_dists):
    strokes = LETTERS[letter_pick.value]
    IMAGES = np.array([letter(strokes, t).ravel() for t in ANGLES])
    MEAN = IMAGES.mean(0)
    _U, S, Vt = np.linalg.svd(IMAGES - MEAN, full_matrices=False)
    var = S**2 / np.sum(S**2)
    # The first two components can tie (they do for the F), so only their plane is well defined.
    # Fix a basis of it: code 1 points at the upright letter.
    _v = Vt[:2] @ (IMAGES[0] - MEAN)
    AXIS1 = (_v @ Vt[:2]) / np.linalg.norm(_v)
    _sep = np.abs(np.arange(720)[:, None] - np.arange(720)[None, :])
    _sep = np.minimum(_sep, 720 - _sep)
    pix = np.sqrt(sq_dists(IMAGES, IMAGES))
    closest_far = pix[_sep >= 20].min()                  # closest pair of rotations at least 10 degrees apart
    neighbour = np.linalg.norm(IMAGES[1] - IMAGES[0])
    return AXIS1, MEAN, closest_far, neighbour, strokes, var


@app.cell
def _(AXIS1, MEAN, N, encoder_pick, letter, np, seed, strokes):
    _rng = np.random.default_rng(seed.value)
    _w, _a = _rng.normal(size=N * N), _rng.normal(size=(8, N * N)) / 10
    if encoder_pick.value == "first principal component":
        encode = lambda t: (letter(strokes, t).ravel() - MEAN) @ AXIS1
    elif encoder_pick.value == "random linear":
        encode = lambda t: letter(strokes, t).ravel() @ _w
    else:
        encode = lambda t: np.tanh(_a @ letter(strokes, t).ravel()).sum() + np.sin(letter(strokes, t).ravel() @ _w)

    _g = lambda t: encode(t) - encode(t + np.pi)
    lo, hi = 0.0, np.pi
    assert _g(lo) * _g(hi) <= 0                          # g(pi) = -g(0): the proof of Proposition 2
    for _ in range(50):
        _mid = (lo + hi) / 2
        lo, hi = (lo, _mid) if _g(lo) * _g(_mid) <= 0 else (_mid, hi)
    twin = lo
    assert abs(encode(twin) - encode(twin + np.pi)) < 1e-8
    return encode, twin


@app.cell
def _(ANGLES, INK, N, RED, checks, closest_far, encode, letter, letter_pick, mo, neighbour, np, plt, strokes, twin):
    _deg = np.degrees(ANGLES[::4])
    _codes = np.array([encode(t) for t in ANGLES[::4]])
    _fig = plt.figure(figsize=(10, 3.4), constrained_layout=True)
    _gs = _fig.add_gridspec(1, 4, width_ratios=[3, 1, 1, 0.1])
    _ax = _fig.add_subplot(_gs[0])
    _ax.plot(_deg, _codes, color=INK, lw=2)
    _ax.axhline(encode(twin), color=RED, ls="--", lw=1)
    for _d in (np.degrees(twin), np.degrees(twin) + 180):
        _ax.plot([_d], [encode(twin)], "o", color=RED, ms=8)
    _ax.set(xlim=(0, 360), xticks=range(0, 361, 90), xlabel="rotation angle (degrees)", ylabel="code")
    for _k, _t in enumerate((twin, twin + np.pi)):
        _axi = _fig.add_subplot(_gs[_k + 1])
        _axi.imshow(1 - letter(strokes, _t), cmap="gray", vmin=0, vmax=1)
        _axi.set(xticks=[], yticks=[], title=f"{np.degrees(_t) % 360:.1f}°")
    _same_image = np.linalg.norm(letter(strokes, twin) - letter(strokes, twin + np.pi)) < 1e-6
    mo.vstack([
        checks(f"Bisection found opposite rotations {np.degrees(twin):.1f}° and {np.degrees(twin) + 180:.1f}° "
               "with equal codes (to 1e-8), as Proposition 2 promises for every continuous encoder.",
               f"Closest pair of rotations at least 10° apart: pixel distance {closest_far:.2f}, against "
               f"{neighbour:.3f} between neighbouring half-degree rotations."),
        _fig,
        mo.callout(mo.md(
            f"With **{letter_pick.value}**, the two rotations with equal codes are "
            + ("**the same image**: the H looks the same after a half turn, so its 720 images trace the loop twice "
               "and sharing a code is no failure." if _same_image else
               "**different images**. The encoder has glued two different inputs together.")), kind="neutral"),
        mo.callout(mo.md("**Try it.** Switch to the H. How many distinct images are there now? Which assert in the post's "
                         "notebook would break, and why does Proposition 2 still hold?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Build a topology on three points

    Tick the subsets of $X = \{a, b, c\}$ you want to call open. The check runs Definition 2:
    $\emptyset$ and $X$ must be open, and unions and intersections of open sets must be open.
    """)
    return


@app.cell
def _(chain, combinations):
    def powerset(xs):
        xs = list(xs)
        return [frozenset(c) for c in chain.from_iterable(combinations(xs, r) for r in range(len(xs) + 1))]


    def problems(T, X):
        T, out = set(T), []
        for need in (frozenset(), frozenset(X)):
            if need not in T:
                out.append(f"{fmt(need)} is missing")
        for a in T:
            for b in T:
                if a | b not in T:
                    out.append(f"{fmt(a)} ∪ {fmt(b)} = {fmt(a | b)} is missing")
                if a & b not in T:
                    out.append(f"{fmt(a)} ∩ {fmt(b)} = {fmt(a & b)} is missing")
        return sorted(set(out))


    def fmt(s):
        return "∅" if not s else "{" + ", ".join(sorted(map(str, s))) + "}"


    def count_topologies(n):
        X = frozenset(range(n))
        middle = [s for s in powerset(X) if 0 < len(s) < n]
        return sum(not problems(set(extra) | {frozenset(), X}, X) for extra in powerset(middle))


    X3 = frozenset("abc")
    assert [count_topologies(n) for n in (1, 2, 3)] == [1, 4, 29]
    assert not problems(powerset(X3), X3) and not problems([frozenset(), X3], X3)
    assert problems([frozenset(), frozenset("a"), frozenset("b"), X3], X3)
    return X3, fmt, powerset, problems


@app.cell
def _(X3, fmt, mo, powerset):
    subset_pick = mo.ui.multiselect(options=[fmt(s) for s in powerset(X3)], value=["∅", "{a}", "{a, b, c}"],
                                    label="Open sets")
    subset_pick
    return (subset_pick,)


@app.cell
def _(X3, checks, fmt, mo, powerset, problems, subset_pick, verdict):
    _chosen = [s for s in powerset(X3) if fmt(s) in subset_pick.value]
    _bad = problems(_chosen, X3)
    mo.vstack([
        checks("There are 1, 4 and 29 topologies on sets of 1, 2 and 3 points.",
               "The discrete and trivial collections pass; {∅, {a}, {b}, X} fails."),
        verdict(not _bad, f"**A topology.** {len(_chosen)} open sets pass every axiom.",
                "**Not a topology.** " + "; ".join(_bad[:4]) + ("…" if len(_bad) > 4 else "")),
        mo.callout(mo.md("**Try it.** Find a topology on {a, b, c} with exactly four open sets. How many "
                         "different ones are there?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Same nearness, different distances

    Proposition 1 rests on $\|x\|_\infty \le \|x\|_2 \le \|x\|_1 \le n\,\|x\|_\infty$. Pick a dimension
    and see how close random vectors come to each bound. The constant $n$ in the last bound grows
    with the dimension, but it is always finite, and that is all the topology needs.
    """)
    return


@app.cell
def _(mo):
    dim = mo.ui.slider(1, 200, value=2, label="Dimension n", show_value=True)
    dim
    return (dim,)


@app.cell
def _(checks, dim, mo, np):
    _rng = np.random.default_rng(1)
    _x = _rng.normal(size=(20_000, dim.value))
    _linf, _l2, _l1 = np.abs(_x).max(1), np.linalg.norm(_x, axis=1), np.abs(_x).sum(1)
    assert np.all(_linf <= _l2 + 1e-12) and np.all(_l2 <= _l1 + 1e-12) and np.all(_l1 <= dim.value * _linf + 1e-12)
    _e = np.ones(dim.value)
    assert np.isclose(np.abs(_e).sum(), dim.value * np.abs(_e).max())   # the all-ones vector meets the last bound
    mo.vstack([
        checks(f"In dimension {dim.value}, all 20,000 random vectors satisfy the three inequalities.",
               "The all-ones vector meets ‖x‖₁ = n‖x‖∞ exactly, so the constant n cannot be lowered."),
        mo.md(f"Largest ratios seen: ‖x‖₂/‖x‖∞ = {(_l2 / _linf).max():.2f}, ‖x‖₁/‖x‖₂ = {(_l1 / _l2).max():.2f}, "
              f"‖x‖₁/‖x‖∞ = {(_l1 / _linf).max():.2f} (bound: {dim.value})."),
        mo.callout(mo.md("**Try it.** Do the three norms still give the same topology on an infinite-dimensional "
                         "space of sequences? What happens to the constant n?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Every function on a circle repeats itself

    A random smooth function $f$ on the circle, and the same function shifted by an angle $\alpha$.
    Proposition 2 is the case $\alpha = 180°$. Wherever the two curves cross, $f$ takes the same value
    at two points $\alpha$ apart.
    """)
    return


@app.cell
def _(mo):
    fseed = mo.ui.slider(0, 100, value=3, label="Random function", show_value=True)
    alpha = mo.ui.slider(5, 355, step=5, value=180, label="Shift α (degrees)", show_value=True)
    mo.hstack([fseed, alpha], justify="start", gap=2)
    return alpha, fseed


@app.cell
def _(BLUE, RED, alpha, checks, fseed, mo, np, plt):
    _rng = np.random.default_rng(fseed.value)
    _a, _b = _rng.normal(size=6), _rng.normal(size=6)
    _f = lambda t: sum(_a[k] * np.cos(k * t) + _b[k] * np.sin(k * t) for k in range(6))
    _t = np.linspace(0, 2 * np.pi, 2001)
    _shift = np.radians(alpha.value)
    _g = _f(_t) - _f(_t + _shift)
    assert abs(_g[:-1].mean()) < 1e-9 and _g.min() <= 0 <= _g.max()   # g averages to 0, so it crosses 0
    _cross = np.where(np.sign(_g[:-1]) != np.sign(_g[1:]))[0]
    _fig, _ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    _ax.plot(np.degrees(_t), _f(_t), color=BLUE, lw=2, label="f(θ)")
    _ax.plot(np.degrees(_t), _f(_t + _shift), color=RED, lw=2, ls="--", label=f"f(θ + {alpha.value}°)")
    for _k in _cross:
        _ax.plot([np.degrees(_t[_k])], [_f(_t[_k])], "o", color="black", ms=5)
    _ax.set(xlim=(0, 360), xticks=range(0, 361, 90), xlabel="θ (degrees)")
    _ax.legend(frameon=False, loc="upper right")
    mo.vstack([
        checks(f"g(θ) = f(θ) − f(θ + {alpha.value}°) averages to zero around the circle, so it changes sign: "
               f"{len(_cross)} crossings here."),
        _fig,
        mo.callout(mo.md("**Try it.** Why does every shift work, not just 180°? Hint: integrate g over a full turn."),
                   kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Count vertices, edges and faces

    Each shape is built from triangles (or edges, for the circle). The Euler characteristic is the
    alternating count, and the Betti numbers come from ranks of boundary matrices.
    Theorem 1 says the two must agree.
    """)
    return


@app.cell
def _(combinations, np):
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


    def betti(cx):
        top = max(cx)
        rank = {k: np.linalg.matrix_rank(boundary(cx, k)) for k in range(1, top + 1)}
        return [int(len(cx[k]) - rank.get(k, 0) - rank.get(k + 1, 0)) for k in range(top + 1)]


    def euler(cx):
        return sum((-1) ** k * len(v) for k, v in cx.items())


    def torus(n, m):
        v = lambda i, j: (i % n) * m + (j % m)
        return closure([t for i in range(n) for j in range(m)
                        for t in ((v(i, j), v(i + 1, j), v(i + 1, j + 1)), (v(i, j), v(i, j + 1), v(i + 1, j + 1)))])


    def cylinder(n, rings):
        """rings stacked circles of n vertices, joined by triangles: an annulus (or a tube)."""
        v = lambda r, i: r * n + (i % n)
        return closure([t for r in range(rings - 1) for i in range(n)
                        for t in ((v(r, i), v(r, i + 1), v(r + 1, i)), (v(r, i + 1), v(r + 1, i), v(r + 1, i + 1)))])


    def polygon(n):
        return closure([(i, (i + 1) % n) for i in range(n)])
    return betti, closure, cylinder, euler, polygon, torus


@app.cell
def _(mo):
    shape_pick = mo.ui.dropdown(options=["point", "circle", "disk", "annulus", "sphere", "torus", "two disjoint circles"],
                                value="torus", label="Shape")
    fineness = mo.ui.slider(3, 12, value=4, label="Pieces per direction", show_value=True)
    mo.hstack([shape_pick, fineness], justify="start", gap=2)
    return fineness, shape_pick


@app.cell
def _(betti, checks, closure, cylinder, euler, fineness, mo, polygon, shape_pick, torus):
    _n = fineness.value
    if shape_pick.value == "point":
        _cx = closure([(0,)])
    elif shape_pick.value == "circle":
        _cx = polygon(_n)
    elif shape_pick.value == "disk":
        _cx = closure([(0, i, i % _n + 1) for i in range(1, _n + 1)])          # a fan of triangles
    elif shape_pick.value == "annulus":
        _cx = cylinder(_n, 2)
    elif shape_pick.value == "sphere":
        _cx = closure([(0, i, i % _n + 1) for i in range(1, _n + 1)] + [(_n + 1, i, i % _n + 1) for i in range(1, _n + 1)])
    elif shape_pick.value == "torus":
        _cx = torus(_n, _n + 1)
    else:
        _cx = closure([(i, (i + 1) % _n) for i in range(_n)] + [(_n + i, _n + (i + 1) % _n) for i in range(_n)])
    _chi, _b = euler(_cx), betti(_cx)
    assert _chi == sum((-1) ** k * bk for k, bk in enumerate(_b))
    _terms = [f"{'+' if k % 2 == 0 and k else '−' if k % 2 else ''} {len(_cx[k])}" for k in sorted(_cx)]
    mo.vstack([
        checks(f"χ = {' '.join(_terms).strip()} = {_chi}, and b₀ − b₁ + b₂ = {_chi} (Euler–Poincaré)."),
        mo.md(f"**{shape_pick.value}:** Betti numbers {', '.join(map(str, _b))}: {_b[0]} piece(s), "
              f"{_b[1] if len(_b) > 1 else 0} independent loop(s), {_b[2] if len(_b) > 2 else 0} enclosed cavity(ies)."),
        mo.callout(mo.md("**Try it.** Change *Pieces per direction*. Which numbers change, and which never do?"),
                   kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · How many numbers does the data need?

    TwoNN estimates intrinsic dimension from each point's two nearest neighbours,
    $\hat d = n / \sum_i \log(r_2 / r_1)$. Principal components count flat directions instead.
    Pick a dataset and add pixel noise.
    """)
    return


@app.cell
def _(mo):
    data_pick = mo.ui.dropdown(options=["rotations", "rotations and sizes", "uniform noise"], value="rotations",
                               label="Data")
    noise = mo.ui.slider(0, 0.1, step=0.005, value=0, label="Pixel noise σ", show_value=True)
    npts = mo.ui.slider(100, 600, step=50, value=400, label="Points", show_value=True)
    mo.hstack([data_pick, noise, npts], justify="start", gap=2)
    return data_pick, noise, npts


@app.cell
def _(LETTERS, N, checks, data_pick, letter, mo, noise, np, npts, sq_dists):
    _rng = np.random.default_rng(7)
    _F = LETTERS["F (no symmetry)"]
    _n = npts.value
    if data_pick.value == "rotations":
        _D = np.array([letter(_F, t).ravel() for t in _rng.uniform(0, 2 * np.pi, _n)])
    elif data_pick.value == "rotations and sizes":
        _D = np.array([letter(_F, t, s).ravel() for t, s in zip(_rng.uniform(0, 2 * np.pi, _n), _rng.uniform(0.7, 1.2, _n))])
    else:
        _D = _rng.uniform(0, 1, size=(_n, N * N))
    _D = _D + noise.value * _rng.normal(size=_D.shape)
    _d2 = sq_dists(_D, _D)
    np.fill_diagonal(_d2, np.inf)
    _d2.sort(1)
    _id = _n / np.sum(np.log(np.sqrt(_d2[:, 1] / _d2[:, 0])))
    _s = np.linalg.svd(_D - _D.mean(0), compute_uv=False)
    _cum = np.cumsum(_s**2) / np.sum(_s**2)
    _k99 = int(np.searchsorted(_cum, 0.99) + 1)
    mo.vstack([
        checks(f"TwoNN on {_n} points in ℝ¹⁰²⁴: estimated intrinsic dimension {_id:.2f}.",
               f"Principal components needed for 99% of the variance: {_k99}."),
        mo.callout(mo.md("**Try it.** With *rotations*, raise the noise from 0 to 0.1. Where does the estimate "
                         "stop being close to 1? Does adding points help?"), kind="info"),
    ])
    return


@app.cell
def _(mo):
    # Each question: the prompt, four options, the index of the right one, and a note per option.
    # The note on the right option is the full explanation; the others say why that pick is wrong.
    QUIZ = [
        {
            "q": "A variational autoencoder is trained on photos of one object on a turntable, taken from every angle. Its latent space is one number. What must happen?",
            "options": [
                "With enough data and training, every viewing angle gets its own latent value.",
                "Any continuous encoder gives some two different viewing angles the same latent value.",
                "The decoder has to become discontinuous, but the encoder is fine.",
                "The latent space automatically grows to two dimensions.",
            ],
            "answer": 1,
            "notes": [
                "No amount of data helps: the obstruction is topological. The photos form a loop, and Proposition 2 rules out a continuous one-to-one map from a loop to a line.",
                "The views form a loop, and every continuous map from a loop to the line takes equal values at two opposite points (Proposition 2). The only escapes are a discontinuous encoder, which sends nearby views to distant codes, or a latent space with room for a loop, such as a circle (Davidson et al. 2018).",
                "The problem appears before the decoder: two different inputs already share a code.",
                "A latent space's dimension is a design choice; training cannot change it.",
            ],
        },
        {
            "q": "Proposition 2 is about opposite points. Does every continuous function on a circle also repeat a value at two points 90° apart?",
            "options": [
                "No, only opposite points are guaranteed.",
                "Only if the function is smooth.",
                "Yes, and the same holds for any fixed shift α.",
                "Only for shifts that divide 360°.",
            ],
            "answer": 2,
            "notes": [
                "Try section 4 with α = 90°: the two curves always cross.",
                "Continuity is enough; the argument uses only the intermediate value theorem.",
                "Let g(θ) = f(θ) − f(θ + α). Over a full turn, g integrates to zero, because both terms integrate to the same value. So g is positive somewhere and negative somewhere (or zero everywhere), and the intermediate value theorem gives a zero. Section 4 checks this for any shift you choose.",
                "The integral argument works for every shift, not only divisors of 360°.",
            ],
        },
        {
            "q": "You compute the topology that the Euclidean distance gives on a dataset of 10,000 distinct points. What do you get?",
            "options": [
                "The discrete topology: every single point is an open set.",
                "The trivial topology: only the empty set and the whole dataset are open.",
                "It depends on the intrinsic dimension of the data.",
                "A topology with one hole per cluster.",
            ],
            "answer": 0,
            "notes": [
                "A ball smaller than the smallest distance between two points contains only its centre, so every point is open, and so is every union of points. Any finite metric space is discrete. That is why topological data analysis studies a dataset across all scales at once (persistent homology, Carlsson 2009) instead of at one scale.",
                "That would make every map into the dataset continuous; distances give far more open sets than that.",
                "For a finite set, any metric gives the same discrete topology, whatever the data looks like.",
                "Holes only appear when you look at the data at some positive scale, which is what persistent homology does.",
            ],
        },
        {
            "q": "Which pair of spaces is homotopy equivalent?",
            "options": [
                "A circle and a point.",
                "A sphere (the surface) and a point.",
                "A solid ball and a point.",
                "A torus and a sphere.",
            ],
            "answer": 2,
            "notes": [
                "Their Euler characteristics are 0 and 1, and χ is a homotopy invariant (Theorem 1). A circle shrinks to a point only inside the plane, by sliding across the disk it bounds.",
                "χ is 2 for the sphere and 1 for the point, so they are not homotopy equivalent. The review's example gets this wrong.",
                "Slide every point of the ball along a straight line to the centre. That is a homotopy from the identity to a constant map, so the ball is homotopy equivalent to a point, and both have χ = 1.",
                "χ is 0 for the torus and 2 for the sphere; the torus also has two independent loops (b₁ = 2) that the sphere lacks.",
            ],
        },
        {
            "q": "Principal component analysis needs 16 components to capture 99% of the variance of images of one object rotating in the plane. What does that say about the data's intrinsic dimension?",
            "options": [
                "It is 16.",
                "It is at least 16.",
                "Little: a curved one-dimensional loop can need many flat directions.",
                "It is 99% of 16.",
            ],
            "answer": 2,
            "notes": [
                "PCA measures how many flat directions you need, not how many numbers describe each point.",
                "The rotating F needs 16 components and has intrinsic dimension 1.",
                "The rotating F in the post is exactly this case: 16 components for 99%, but TwoNN estimates 0.97, and the angle alone describes every image. Curvature spreads a low-dimensional set over many flat directions.",
                "Variance percentages and dimensions are different kinds of quantity.",
            ],
        },
        {
            "q": "Adding pixel noise of 0.05 to the rotating F images raises the TwoNN estimate from about 1 to over 50. Why?",
            "options": [
                "Noise adds new rotation angles.",
                "At the smallest scale, nearest-neighbour distances are dominated by the noise, which spreads in all 1024 directions.",
                "TwoNN is wrong whenever data has noise.",
                "Noise changes the topology of the loop.",
            ],
            "answer": 1,
            "notes": [
                "The angles are the same 400 as before; only pixels changed.",
                "TwoNN looks only at each point's two nearest neighbours, the smallest scale in the data. There the noise, not the loop, sets the distances, and noise fills every direction. At larger scales the loop is still there. This is the review's caveat that a data manifold may not have a consistent dimension (section 6 lets you vary the noise).",
                "It is accurate on noisy data at scales above the noise; the trouble is that it measures only the smallest scale.",
                "The loop is still one loop at larger scales; noise blurs it rather than cutting or gluing it.",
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

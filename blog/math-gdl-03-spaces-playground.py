import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium", app_title="Math for GDL, Part 3 · Playground")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Math for GDL, Part 3 · Playground

    This page runs Python in your browser. It is the interactive companion to
    [Length, Distance, and Angle](../math-gdl-03-spaces.html), which follows §1.3 and §2 of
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
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    plt.rcParams.update({"font.size": 12})
    BLUE, RED, GREY = "#1d4ed8", "#b91c1c", "#6b7280"
    rng = np.random.default_rng(3)


    def checks(*lines):
        """Green box listing claims whose asserts just passed."""
        return mo.callout(mo.md("\n".join(f"- ✓ {line}" for line in lines)), kind="success")


    def verdict(passed, yes, no):
        return mo.callout(mo.md(yes if passed else no), kind="success" if passed else "danger")


    def lp(u, p):
        """The L_p 'norm' of u, for any p > 0 (a true norm only when p >= 1)."""
        u = np.abs(np.asarray(u, float))
        return u.max(axis=-1) if p == np.inf else (u ** p).sum(axis=-1) ** (1 / p)
    return BLUE, Figure, FigureCanvasAgg, GREY, RED, checks, lp, mo, np, plt, rng, verdict


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · The opening puzzle

    Each image is a $32 \times 32$ array of numbers between 0 (white) and 1 (ink). The
    Euclidean distance between two images treats them as vectors with 1,024 entries. The
    *orbit distance* of Proposition 3 first shifts the second image to its best match.
    """)
    return


@app.cell
def _(Figure, FigureCanvasAgg, checks, np, rng):
    _cache = {}


    def glyph(ch, n=32, size=0.75, up=8):
        """Render one character as an n x n grayscale image (1 = ink), drawn at 8x and averaged down."""
        if ch not in _cache:
            fig = Figure(figsize=(1, 1), dpi=n * up)
            FigureCanvasAgg(fig)
            fig.text(0.5, 0.5, ch, ha="center", va="center_baseline", fontsize=72 * size,
                     family="DejaVu Sans")
            fig.canvas.draw()
            img = 1 - np.asarray(fig.canvas.buffer_rgba())[..., 0].astype(float) / 255
            _cache[ch] = img.reshape(n, up, n, up).mean(axis=(1, 3))
        return _cache[ch]


    def orbit_distance(x, y):
        """min over all 2D cyclic shifts g of ||x - g.y||_2, computed with the FFT."""
        corr = np.real(np.fft.ifft2(np.fft.fft2(x) * np.conj(np.fft.fft2(y))))
        return np.sqrt(max((x ** 2).sum() + (y ** 2).sum() - 2 * corr.max(), 0.0))


    F = glyph("F")
    _moved = np.roll(F, 3, axis=1)
    _l2 = lambda a, b: np.linalg.norm(a - b)
    assert all(_l2(F, glyph(c)) < _l2(F, _moved) for c in "EPL")
    assert _l2(F, np.zeros_like(F)) < _l2(F, _moved)
    _perm = rng.permutation(1024)
    assert np.isclose(_l2(F.ravel()[_perm], _moved.ravel()[_perm]), _l2(F, _moved))
    _brute = min(_l2(F, np.roll(glyph("E"), (i, j), axis=(0, 1))) for i in range(32) for j in range(32))
    assert np.isclose(orbit_distance(F, glyph("E")), _brute)
    assert np.isclose(orbit_distance(F, _moved), 0, atol=1e-6)
    checks(
        "The F moved 3 pixels right is farther from the F than the E, P, L and a blank image (Fig. 1).",
        "Shuffling every image's pixels in the same way changes no distance.",
        f"The orbit distance (FFT version = brute force over all 1,024 shifts) is 0 for the moved F "
        f"and {_brute:.2f} for the E.",
    )
    return F, glyph, orbit_distance


@app.cell
def _(mo):
    shift_x = mo.ui.slider(-8, 8, step=1, value=3, label="move the F right by", show_value=True)
    shift_y = mo.ui.slider(-8, 8, step=1, value=0, label="move the F down by", show_value=True)
    compare_to = mo.ui.text(value="EPLT1", label="compare with these characters")
    distance_kind = mo.ui.dropdown(
        options=["Euclidean (L2) on pixels", "L1 on pixels", "orbit distance (best shift, L2)"],
        value="Euclidean (L2) on pixels", label="distance")
    mo.vstack([mo.hstack([shift_x, shift_y]), mo.hstack([compare_to, distance_kind])])
    return compare_to, distance_kind, shift_x, shift_y


@app.cell(hide_code=True)
def _(F, GREY, RED, compare_to, distance_kind, glyph, mo, np, orbit_distance, plt, shift_x, shift_y):
    _moved = np.roll(F, (shift_y.value, shift_x.value), axis=(0, 1))
    _measure = {
        "Euclidean (L2) on pixels": lambda a, b: np.linalg.norm(a - b),
        "L1 on pixels": lambda a, b: np.abs(a - b).sum(),
        "orbit distance (best shift, L2)": orbit_distance,
    }[distance_kind.value]
    _items = [(c, glyph(c)) for c in dict.fromkeys(compare_to.value.replace(" ", ""))][:8]
    _items += [("blank", np.zeros_like(F)), ("moved F", _moved)]
    _scored = sorted(((n, img, _measure(F, img)) for n, img in _items), key=lambda t: t[2])
    _fig, _axes = plt.subplots(1, len(_scored) + 1, figsize=(1.6 * (len(_scored) + 1), 2.3),
                               constrained_layout=True)
    _axes[0].imshow(F, cmap="Greys", vmin=0, vmax=1)
    _axes[0].set_title("original")
    for _ax, (_n, _img, _d) in zip(_axes[1:], _scored):
        _ax.imshow(_img, cmap="Greys", vmin=0, vmax=1)
        _ax.set_title(_n, color=RED if _n == "moved F" else "black")
        _ax.set_xlabel(f"{_d:.2f}", color=RED if _n == "moved F" else "black")
    for _ax in _axes:
        _ax.set_xticks([]); _ax.set_yticks([])
        for _s in _ax.spines.values():
            _s.set_color(GREY)
    _rank = [n for n, _, _ in _scored].index("moved F") + 1
    mo.vstack([
        _fig,
        mo.md(f"Sorted from closest to farthest. The moved F ranks **{_rank} of {len(_scored)}**."),
        mo.callout(mo.md(
            "**Try it.** Move the F by 1 pixel, then 2. When does it stop being the closest image? "
            "Does L1 on pixels behave any better? Then switch to the orbit distance: why is the moved "
            "F now at distance 0 whatever the shift, and what still separates F from E?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Vector spaces

    The eight rules of Definition 1, spot-checked on random vectors. The third space is the
    strange one from the post: positive numbers, where *adding* means multiplying and
    *scaling* means taking a power.
    """)
    return


@app.cell
def _(checks, np, rng):
    def axioms(add, scale, zero, neg, sample, close, member=lambda u: True, trials=200):
        """Spot-check the eight vector-space rules, plus closure (results stay in the set)."""
        ok = {k: True for k in ["closure", "+ associative", "+ commutative", "zero vector",
                                "negatives", "α(u+v) = αu+αv", "(α+β)v = αv+βv", "α(βv) = (αβ)v", "1·v = v"]}
        for _ in range(trials):
            u, v, w = sample(), sample(), sample()
            a, b = rng.normal(size=2)
            ok["closure"] &= bool(member(add(u, v)) and member(scale(a, u)))
            ok["+ associative"] &= bool(close(add(u, add(v, w)), add(add(u, v), w)))
            ok["+ commutative"] &= bool(close(add(u, v), add(v, u)))
            ok["zero vector"] &= bool(zero is not None and member(zero) and close(add(u, zero), u))
            ok["negatives"] &= bool(zero is not None and member(neg(v)) and close(add(v, neg(v)), zero))
            ok["α(u+v) = αu+αv"] &= bool(close(scale(a, add(u, v)), add(scale(a, u), scale(a, v))))
            ok["(α+β)v = αv+βv"] &= bool(close(scale(a + b, v), add(scale(a, v), scale(b, v))))
            ok["α(βv) = (αβ)v"] &= bool(close(scale(a, scale(b, v)), scale(a * b, v)))
            ok["1·v = v"] &= bool(close(scale(1.0, u), u))
        return ok


    _r4 = axioms(lambda u, v: u + v, lambda a, u: a * u, np.zeros(4), lambda u: -u,
                 lambda: rng.normal(size=4), np.allclose)
    assert all(_r4.values())
    _xs = np.linspace(0, 1, 101)
    _rand_fn = lambda: (lambda c: (lambda x: c[0] * np.sin(c[1] * x) + c[2] * x ** 2))(rng.normal(size=3))
    _fns = axioms(lambda f, g: (lambda x: f(x) + g(x)), lambda a, f: (lambda x: a * f(x)), lambda x: 0 * x,
                  lambda f: (lambda x: -f(x)), _rand_fn, lambda f, g: np.allclose(f(_xs), g(_xs)))
    assert all(_fns.values())
    _pos = axioms(lambda u, v: u * v, lambda a, u: u ** a, 1.0, lambda u: 1 / u,
                  lambda: np.exp(rng.normal()), np.isclose, member=lambda u: u > 0)
    assert all(_pos.values())
    assert np.isclose(np.sum([0.7, 0.2, 0.1, 0.0]) + np.sum([0.1, 0.1, 0.4, 0.4]), 2.0)
    checks(
        "ℝ⁴ (one reading per station) passes all eight rules.",
        "Real functions on [0, 1], added and scaled pointwise, pass all eight rules.",
        "Positive numbers with u ⊕ v = uv and α ⊙ u = u^α pass all eight rules; the zero vector is 1.",
        "Two probability vectors add up to entries summing to 2, so they are not a vector space.",
    )
    return (axioms,)


@app.cell
def _(mo):
    positive_ops = mo.ui.dropdown(
        options=["u ⊕ v = uv,  α ⊙ u = u^α",
                 "u ⊕ v = u + v,  α ⊙ u = αu",
                 "u ⊕ v = uv,  α ⊙ u = αu",
                 "u ⊕ v = max(u, v),  α ⊙ u = u^α"],
        value="u ⊕ v = uv,  α ⊙ u = u^α", label="operations on the positive numbers")
    positive_ops
    return (positive_ops,)


@app.cell(hide_code=True)
def _(axioms, mo, np, positive_ops, rng):
    _ops = {
        "u ⊕ v = uv,  α ⊙ u = u^α": (lambda u, v: u * v, lambda a, u: u ** a, 1.0, lambda u: 1 / u),
        "u ⊕ v = u + v,  α ⊙ u = αu": (lambda u, v: u + v, lambda a, u: a * u, None, lambda u: -u),
        "u ⊕ v = uv,  α ⊙ u = αu": (lambda u, v: u * v, lambda a, u: a * u, 1.0, lambda u: 1 / u),
        "u ⊕ v = max(u, v),  α ⊙ u = u^α": (lambda u, v: np.maximum(u, v), lambda a, u: u ** a, None, lambda u: u),
    }[positive_ops.value]
    _res = axioms(*_ops, sample=lambda: np.exp(rng.normal()), close=np.isclose, member=lambda u: np.all(u > 0))
    _rows = "\n".join(f"| {k} | {'✓' if v else '✗'} |" for k, v in _res.items())
    mo.vstack([
        mo.md("| rule | holds? |\n|---|---|\n" + _rows),
        mo.callout(mo.md(
            "**Try it.** Ordinary addition fails twice. The zero vector would have to be 0, which is not "
            "positive, and scaling by a negative number leaves the set. Mixing multiplication with ordinary "
            "scaling breaks a distributive rule: which one, and why? With `max`, which rules survive?"),
            kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Tensors and Einstein summation

    `np.einsum` reads Einstein notation literally: a repeated index is summed over, and the
    indices after `->` are kept.
    """)
    return


@app.cell
def _(checks, np, rng):
    T = np.arange(1, 13).reshape(3, 2, 2)                  # the review's 3 x 2 x 2 example
    _v = np.array([1.0, 10.0])
    _M = np.einsum("ijk,j->ik", T, _v)
    assert np.allclose(_M, [[31, 42], [75, 86], [119, 130]])
    _X = rng.normal(size=(8, 3, 32, 32))
    _W = rng.normal(size=(16, 3))
    _out = np.einsum("oc,bchw->bohw", _W, _X)
    assert _out.shape == (8, 16, 32, 32) and np.allclose(_out[2, :, 5, 7], _W @ _X[2, :, 5, 7])
    checks(
        "T_ijk v^j = M_ik with v = (1, 10) gives M = [[31, 42], [75, 86], [119, 130]].",
        "A 1 × 1 convolution is einsum('oc,bchw->bohw', W, X): one contraction over the channel c.",
    )
    return (T,)


@app.cell
def _(mo):
    einsum_spec = mo.ui.text(value="ijk,j->ik", label="einsum for T (3 × 2 × 2) and v")
    einsum_v = mo.ui.array([mo.ui.number(start=-20, stop=20, step=1, value=x) for x in (1, 10)],
                           label="v")
    mo.hstack([einsum_spec, einsum_v], justify="start")
    return einsum_spec, einsum_v


@app.cell(hide_code=True)
def _(T, einsum_spec, einsum_v, mo, np):
    _v = np.array(einsum_v.value, float)
    try:
        _ops = (T, _v) if "," in einsum_spec.value else (T,)
        _res = np.einsum(einsum_spec.value, *_ops)
        _out = mo.md(f"Result, shape `{_res.shape}`:\n\n```\n{np.array2string(np.asarray(_res), precision=1)}\n```")
    except Exception as _e:
        _out = mo.callout(mo.md(f"NumPy says: `{_e}`"), kind="danger")
    mo.vstack([
        mo.md("T has slices [[1, 2], [3, 4]], [[5, 6], [7, 8]] and [[9, 10], [11, 12]]."),
        _out,
        mo.callout(mo.md(
            "**Try it.** `ijk,k->ij` contracts the last index instead. `ijk->ik` sums over `j` without "
            "multiplying by anything. What does `ijk,j->` compute? Why does `ijk,i->jk` fail with two "
            "entries in v?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Norms and their symmetries

    The unit ball of a norm is every vector of length at most 1. A rotation keeps every length
    exactly when it maps the unit ball onto itself.
    """)
    return


@app.cell
def _(checks, lp, np, rng):
    def rot(deg):
        t = np.deg2rad(deg)
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


    for _p in [1, 2, 3, np.inf]:
        for _ in range(300):
            _u, _w = rng.normal(size=(2, 4))
            _c = rng.normal()
            assert np.isclose(lp(_c * _u, _p), abs(_c) * lp(_u, _p))
            assert lp(_u + _w, _p) <= lp(_u, _p) + lp(_w, _p) + 1e-12
    assert np.isclose(lp([1, 1], 0.5), 4.0) and lp([1, 0], 0.5) + lp([0, 1], 0.5) == 2
    _sample = rng.normal(size=(20, 2))
    _keeps_l1 = [a for a in range(360) if np.allclose(lp(_sample @ rot(a).T, 1), lp(_sample, 1))]
    assert _keeps_l1 == [0, 90, 180, 270]
    anomaly = np.array([18.0, 12.0, 15.0, 9.0]) - 13.5
    assert np.isclose(lp(anomaly, 1), 12) and np.isclose(lp(anomaly, np.inf), 4.5)
    checks(
        "L1, L2, L3 and L∞ pass homogeneity and the triangle inequality on 300 random pairs each.",
        "For p = 1/2 the triangle inequality fails: ‖(1, 1)‖ = 4 > 1 + 1.",
        "Among whole-degree rotations, only 0°, 90°, 180° and 270° keep every L1 length.",
        "The stations' anomaly (4.5, −1.5, 1.5, −4.5) has L1 norm 12 and L∞ norm 4.5.",
    )
    return anomaly, rot


@app.cell
def _(mo, np):
    norm_p = mo.ui.dropdown(options={"0.5": 0.5, "1": 1, "1.5": 1.5, "2": 2, "3": 3, "6": 6, "∞": np.inf},
                            value="1", label="norm L_p, p =")
    turn = mo.ui.slider(0, 90, step=5, value=30, label="rotate by (degrees)", show_value=True)
    mo.hstack([norm_p, turn], justify="start")
    return norm_p, turn


@app.cell(hide_code=True)
def _(BLUE, GREY, RED, anomaly, lp, mo, norm_p, np, plt, rot, turn, verdict):
    _p = norm_p.value
    _phi = np.linspace(0, 2 * np.pi, 721)
    _circ = np.stack([np.cos(_phi), np.sin(_phi)], axis=1)
    _ball = _circ / lp(_circ, _p)[:, None]
    _turned = _ball @ rot(turn.value).T
    _fig, _ax = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    _ax.fill(*_ball.T, color=BLUE, alpha=0.12)
    _ax.plot(*_ball.T, color=BLUE, lw=2.4, label="unit ball")
    _ax.plot(*_turned.T, color=RED, lw=1.8, ls="--", label=f"rotated by {turn.value}°")
    _ax.set_aspect("equal"); _ax.set_xlim(-1.6, 1.6); _ax.set_ylim(-1.6, 1.6)
    _ax.axhline(0, color=GREY, lw=0.6); _ax.axvline(0, color=GREY, lw=0.6)
    _ax.legend(loc="lower left", fontsize=10, frameon=False)
    _change = np.abs(lp(_circ @ rot(turn.value).T, _p) / lp(_circ, _p) - 1).max()
    _is_norm = _p >= 1
    _name = "∞" if _p == np.inf else f"{_p:g}"
    mo.vstack([
        mo.hstack([_fig, mo.vstack([
            verdict(_change < 1e-9,
                    f"A {turn.value}° rotation keeps every L{_name} length.",
                    f"A {turn.value}° rotation changes some L{_name} lengths, by up to {100 * _change:.0f}%."),
            verdict(_is_norm,
                    f"L{_name} is a norm: its unit ball is convex.",
                    f"L{_name} is **not** a norm: (1, 0) and (0, 1) have length 1 each, but their sum has "
                    f"length {lp([1, 1], _p):.0f}. The dent in the ball is the broken triangle inequality."),
            mo.md(f"The stations' anomaly (4.5, −1.5, 1.5, −4.5) has L{_name} size **{lp(anomaly, _p):.2f}**."),
        ])], justify="start"),
        mo.callout(mo.md(
            "**Try it.** Find every p for which a 45° rotation keeps all lengths. Then set p = 0.5: why does "
            "a non-convex ball mean the triangle inequality must fail? As p grows, which ball does the shape "
            "approach?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Hausdorff versus Chamfer

    Two point clouds: a ring of 40 points and a slightly jittered copy. The slider adds one stray
    point to the copy.
    """)
    return


@app.cell
def _(checks, np, rng):
    def pairwise(A, B):
        return np.linalg.norm(A[:, None] - B[None], axis=-1)


    def hausdorff(A, B):
        D = pairwise(A, B)
        return max(D.min(axis=1).max(), D.min(axis=0).max())


    def chamfer(A, B):
        D = pairwise(A, B)
        return D.min(axis=1).mean() + D.min(axis=0).mean()


    for _ in range(100):
        _A, _B, _C = rng.normal(size=(20, 3)), rng.normal(size=(25, 3)), rng.normal(size=(15, 3))
        assert np.isclose(hausdorff(_A, _B), hausdorff(_B, _A))
        assert hausdorff(_A, _C) <= hausdorff(_A, _B) + hausdorff(_B, _C) + 1e-9
    _cloud = rng.normal(size=(50, 3))
    assert np.isclose(hausdorff(_cloud, _cloud[rng.permutation(50)]), 0)
    # Chamfer is not a metric: A = {0}, B = {0, 2}, C = {2} on a line break the triangle inequality.
    _a, _b, _c = np.array([[0.0]]), np.array([[0.0], [2.0]]), np.array([[2.0]])
    assert chamfer(_a, _c) == 4 > chamfer(_a, _b) + chamfer(_b, _c) == 2
    checks(
        "Hausdorff distance is symmetric and obeys the triangle inequality on 100 random triples of clouds.",
        "Listing the points in another order leaves it at 0.",
        "Chamfer distance is not a metric: {0}, {0, 2} and {2} on a line give 4 > 1 + 1.",
    )
    return chamfer, hausdorff


@app.cell
def _(mo):
    outlier_at = mo.ui.slider(0, 15, step=0.5, value=0, label="stray point at distance (0 = none)",
                              show_value=True)
    outlier_at
    return (outlier_at,)


@app.cell(hide_code=True)
def _(BLUE, RED, chamfer, hausdorff, mo, np, outlier_at, plt):
    _r = np.random.default_rng(0)
    _t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    _A = np.stack([np.cos(_t), np.sin(_t)], axis=1)
    _B = _A + 0.03 * _r.normal(size=_A.shape)
    if outlier_at.value > 0:
        _B = np.vstack([_B, [[1 + outlier_at.value, 0.0]]])
    _fig, _ax = plt.subplots(figsize=(6.5, 3.2), constrained_layout=True)
    _ax.scatter(*_A.T, s=22, color=BLUE, label="scan A")
    _ax.scatter(*_B.T, s=22, color=RED, marker="x", label="scan B")
    _ax.set_aspect("equal"); _ax.set_xlim(-1.5, 16.5); _ax.set_ylim(-1.5, 1.5)
    _ax.legend(loc="upper right", fontsize=10, frameon=False)
    mo.vstack([
        _fig,
        mo.md(f"Hausdorff distance **{hausdorff(_A, _B):.3f}** · Chamfer distance **{chamfer(_A, _B):.3f}**"),
        mo.callout(mo.md(
            "**Try it.** Move the stray point out to 15. Hausdorff grows with it one for one; why? Chamfer "
            "grows too, but more slowly: by how much per unit, and where does the 1/41 come from?"),
            kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Inner products, angles, and the parallelogram law

    A norm comes from an inner product exactly when the parallelogram law holds
    (Jordan and von Neumann). Pick a norm and two vectors and test it.
    """)
    return


@app.cell
def _(checks, lp, np, rng):
    for _ in range(200):
        _u, _v = rng.normal(size=(2, 4))
        assert abs(2 * lp(_u, 2) ** 2 + 2 * lp(_v, 2) ** 2 - lp(_u + _v, 2) ** 2 - lp(_u - _v, 2) ** 2) < 1e-9
        assert np.isclose((lp(_u + _v, 2) ** 2 - lp(_u - _v, 2) ** 2) / 4, _u @ _v)
        assert abs(_u @ _v) <= lp(_u, 2) * lp(_v, 2) + 1e-12
    _t, _t2 = np.array([18.0, 12.0, 15.0, 9.0]), np.array([16.0, 13.0, 14.0, 12.0])
    _cu, _cv = _t - _t.mean(), _t2 - _t2.mean()
    assert np.isclose(_cu @ _cv / (lp(_cu, 2) * lp(_cv, 2)), np.corrcoef(_t, _t2)[0, 1])
    _v1 = np.array([1.0, 2.0])
    assert np.isclose(lp(2 * _v1, 2) ** 2, 20) and np.isclose(lp(_v1 - _v1, 2) ** 2, 0)
    checks(
        "The L2 norm satisfies the parallelogram law, and polarization gives back the dot product.",
        "Cauchy–Schwarz holds on 200 random pairs.",
        "Pearson correlation equals the cosine between the centred readings of two days.",
        "Without orthogonality, ‖u + v‖² can be bigger (v + v: 20 > 10) or smaller (v − v: 0 < 10) than ‖u‖² + ‖v‖².",
    )
    return


@app.cell
def _(mo, np):
    para_p = mo.ui.dropdown(options={"1": 1, "1.5": 1.5, "2": 2, "3": 3, "∞": np.inf}, value="1",
                            label="norm L_p, p =")
    vec_u = mo.ui.array([mo.ui.slider(-2, 2, step=0.25, value=x, show_value=True) for x in (1, 0)], label="u")
    vec_v = mo.ui.array([mo.ui.slider(-2, 2, step=0.25, value=x, show_value=True) for x in (0, 1)], label="v")
    day_two = mo.ui.array([mo.ui.number(start=-20, stop=40, step=1, value=x, label=n)
                           for x, n in zip((16, 13, 14, 12), ("Aachen", "Berlin", "Cologne", "Dresden"))],
                          label="second day's readings")
    mo.vstack([mo.hstack([para_p, vec_u, vec_v], justify="start"), day_two])
    return day_two, para_p, vec_u, vec_v


@app.cell(hide_code=True)
def _(day_two, lp, mo, np, para_p, vec_u, vec_v, verdict):
    _p = para_p.value
    _u, _v = np.array(vec_u.value, float), np.array(vec_v.value, float)
    _left = 2 * lp(_u, _p) ** 2 + 2 * lp(_v, _p) ** 2
    _right = lp(_u + _v, _p) ** 2 + lp(_u - _v, _p) ** 2
    _name = "∞" if _p == np.inf else f"{_p:g}"
    _polar = (lp(_u + _v, _p) ** 2 - lp(_u - _v, _p) ** 2) / 4
    _t = np.array([18.0, 12.0, 15.0, 9.0])
    _t2 = np.array(day_two.value, float)
    _cu, _cv = _t - _t.mean(), _t2 - _t2.mean()
    if lp(_cv, 2) == 0:
        _corr = mo.md("The second day is flat (all stations equal), so its anomaly has no direction.")
    else:
        _c = _cu @ _cv / (lp(_cu, 2) * lp(_cv, 2))
        _corr = mo.md(f"Correlation with the first day (18, 12, 15, 9): **{_c:.3f}**, an angle of "
                      f"**{np.degrees(np.arccos(np.clip(_c, -1, 1))):.1f}°** between the two anomalies.")
    mo.vstack([
        mo.md(f"2‖u‖² + 2‖v‖² = **{_left:.3f}** and ‖u + v‖² + ‖u − v‖² = **{_right:.3f}** in L{_name}. "
              f"Polarization gives **{_polar:.3f}**; the dot product u · v is **{_u @ _v:.3f}**."),
        verdict(np.isclose(_left, _right),
                "The parallelogram law holds for this pair.",
                f"The parallelogram law fails, so L{_name} does not come from any inner product."),
        _corr,
        mo.callout(mo.md(
            "**Try it.** For L1, find a pair u, v where the law *does* hold. (One pair is not enough: the law "
            "must hold for all pairs.) Then edit the second day: which readings give correlation exactly −1, "
            "and what angle is that?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7 · High dimensions

    Left: the angle between pairs of random vectors with independent standard normal entries.
    Right: one random query attending to 10 random keys.
    """)
    return


@app.cell
def _(checks, np, rng):
    for _d in [3, 30, 300, 3000]:
        _U, _V = rng.normal(size=(2, 20000, _d))
        _cos = (_U * _V).sum(1) / np.linalg.norm(_U, axis=1) / np.linalg.norm(_V, axis=1)
        assert abs(_cos.std() * np.sqrt(_d) - 1) < 0.03
    for _d in [16, 1024]:
        _q, _K = rng.normal(size=(2000, _d)), rng.normal(size=(2000, 10, _d))
        _s = np.einsum("nd,nkd->nk", _q, _K)
        assert abs(_s.var() / _d - 1) < 0.1 and abs((_s / np.sqrt(_d)).var() - 1) < 0.1
    checks(
        "The cosine between two random vectors in d dimensions has spread 1/√d (d = 3 to 3,000).",
        "q · k has variance d, and q · k / √d has variance 1.",
    )
    return


@app.cell
def _(mo):
    dim = mo.ui.slider(steps=[2, 3, 5, 10, 30, 100, 300, 1000, 3000], value=30, label="dimension d",
                       show_value=True)
    scale_scores = mo.ui.switch(value=True, label="divide scores by √d")
    mo.hstack([dim, scale_scores], justify="start")
    return dim, scale_scores


@app.cell(hide_code=True)
def _(BLUE, GREY, RED, dim, mo, np, plt, scale_scores):
    _d = dim.value
    _r = np.random.default_rng(1)
    _U, _V = _r.normal(size=(2, 4000, _d))
    _ang = np.degrees(np.arccos(np.clip((_U * _V).sum(1) / np.linalg.norm(_U, axis=1)
                                        / np.linalg.norm(_V, axis=1), -1, 1)))
    _q, _K = _r.normal(size=(2000, _d)), _r.normal(size=(2000, 10, _d))
    _s = np.einsum("nd,nkd->nk", _q, _K) / (np.sqrt(_d) if scale_scores.value else 1)
    _w = np.exp(_s - _s.max(1, keepdims=True))
    _w /= _w.sum(1, keepdims=True)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
    _a1.hist(_ang, bins=np.linspace(0, 180, 61), color=BLUE, alpha=0.8)
    _a1.set_xlim(0, 180); _a1.set_xticks([0, 45, 90, 135, 180]); _a1.set_yticks([])
    _a1.set_xlabel("angle between two random vectors (°)")
    _a2.bar(range(1, 11), np.sort(_w[0])[::-1], color=BLUE if scale_scores.value else RED)
    _a2.axhline(0.1, color=GREY, ls=":", lw=1.2)
    _a2.set_ylim(0, 1); _a2.set_xticks(range(1, 11))
    _a2.set_xlabel("keys, sorted by weight"); _a2.set_ylabel("attention weight")
    _within = (np.abs(_ang - 90) < 5).mean()
    mo.vstack([
        _fig,
        mo.md(f"In {_d} dimensions, **{100 * _within:.1f}%** of random pairs are within 5° of a right angle. "
              f"Averaged over 2,000 queries, the largest attention weight is **{_w.max(1).mean():.2f}** "
              f"(uniform would be 0.10)."),
        mo.callout(mo.md(
            "**Try it.** Turn off the √d scaling and push d to 3,000. What happens to the largest weight, and "
            "what would the softmax's gradient look like there? With scaling on, does d matter at all?"),
            kind="info"),
    ])
    return


@app.cell
def _(mo):
    # Each question: the prompt, four options, the index of the right one, and a note per option.
    # The note on the right option is the full explanation; the others say why that pick is wrong.
    QUIZ = [
        {
            "q": "A nearest-neighbour classifier compares raw pixels of handwritten digits. Why does it struggle when a test digit is drawn a few pixels off-centre?",
            "options": [
                "Shifting an image changes its Euclidean norm, so distances become unreliable.",
                "Pixel distance compares images position by position, so a shifted digit can sit closer to a different, centred digit.",
                "Euclidean distance on pixels is not a metric, so nearest neighbours are not well defined.",
                "Images are not a vector space, so their distance has no meaning.",
            ],
            "answer": 1,
            "notes": [
                "A shift only moves pixels around, so the image keeps its norm. The trouble is the distance *between* two images.",
                "That is Fig. 1. Pixel distance doesn't know that pixels have neighbours: shuffle every image's pixels the same way and no distance changes. So an F moved three pixels lands farther from itself than an E. Fixes include the orbit distance of Proposition 3, augmentation with shifted copies, or a convolutional network that is shift-equivariant by design.",
                "It is a metric: it comes from the L2 norm (Proposition 2). It just measures the wrong thing for this task.",
                "Arrays of real pixel values add and scale entry by entry, so they do form a vector space.",
            ],
        },
        {
            "q": "A model receives the 3D coordinates of a molecule's atoms and must give the same answer however the molecule is turned. Which input features are safe to use?",
            "options": [
                "Pairwise L1 distances between atoms.",
                "Pairwise L∞ distances between atoms.",
                "Pairwise Euclidean (L2) distances between atoms.",
                "The atoms' x-coordinates, sorted.",
            ],
            "answer": 2,
            "notes": [
                "Rotations change L1 lengths: turning (1, 0) by 45° gives L1 length √2. Only multiples of 90° keep them (section 4).",
                "The L∞ ball is a square, and turning a square moves it (Fig. 3). L∞ distances change under most rotations.",
                "Rotations keep inner products, and so every L2 length and distance. That is why E(n)-equivariant GNNs (Satorras et al. 2021) feed squared Euclidean distances into their layers.",
                "Sorting removes the atom order, but a rotation mixes x with y and z, so the x-coordinates themselves change.",
            ],
        },
        {
            "q": "In a Transformer with d = 1024, queries and keys have unit-variance random entries, and someone drops the 1/√d from the attention scores. What happens to the softmax over 10 keys?",
            "options": [
                "Nothing: softmax only cares about which score is largest.",
                "The weights become nearly uniform, because large dot products cancel out.",
                "The weights pile onto one key (the largest averages above 0.95), and gradients through the softmax become tiny.",
                "Some weights become negative.",
            ],
            "answer": 2,
            "notes": [
                "Softmax depends on the differences between scores, not just their order. Multiply all scores by 32 and the largest one swallows the rest.",
                "The opposite happens. With variance d = 1024 the scores have a typical size of 32, and the top one dominates.",
                "q · k has variance d, so raw scores grow with the dimension and the softmax saturates. Dividing by √d brings the variance back to 1, and the top weight stays near 0.32 at every d (Fig. 4, right). This is the reason Vaswani et al. (2017) give for the factor.",
                "Softmax outputs are always positive and sum to 1.",
            ],
        },
        {
            "q": "Which of these is NOT a vector space under the usual entry-by-entry addition and scaling?",
            "options": [
                "All 32 × 32 arrays of real numbers.",
                "All functions from the four stations to ℝ.",
                "All [8, 3, 32, 32] tensors of real numbers.",
                "All probability distributions over 10 classes.",
            ],
            "answer": 3,
            "notes": [
                "Real arrays of a fixed shape add and scale freely, so this is a vector space. (Clip the values to [0, 1] and it would stop being one.)",
                "This is 𝓕(Ω) with Ω the stations, the same space as ℝ⁴ written another way.",
                "A batch is one long vector of 8 · 3 · 32 · 32 = 24,576 numbers.",
                "Add two distributions and the entries sum to 2; scale by −1 and they go negative. The set is not closed under the operations. It is a convex set inside ℝ¹⁰: averages of distributions are distributions, but sums and negatives are not.",
            ],
        },
        {
            "q": "A network outputs a point cloud and is trained to match a scanned one. The scan has a single stray point about 10 units away. Which loss is thrown off?",
            "options": [
                "The Chamfer distance, because it averages over all points.",
                "The Hausdorff distance, because it reports the single worst point.",
                "Both equally, since both ignore the order of points.",
                "Neither, since both are metrics.",
            ],
            "answer": 1,
            "notes": [
                "Averaging dilutes one bad point. In the notebook, the Chamfer distance only moves from 0.03 to 0.19.",
                "Hausdorff takes a maximum, so one outlier decides the value: it jumps from about 0.03 to about 8 in the notebook. That is one reason point-cloud generators such as Fan et al. (2017) train with Chamfer-type losses instead.",
                "Both ignore order, but they treat outliers very differently: a maximum versus an average.",
                "Being a metric says nothing about robustness. Chamfer is not even a metric (it can break the triangle inequality), and it is still the more forgiving of the two.",
            ],
        },
        {
            "q": "Two unrelated embeddings in a 1,000-dimensional space are drawn at random. What cosine similarity should you expect between them?",
            "options": [
                "About 0.5, halfway between aligned and orthogonal.",
                "About 0, give or take about 0.03.",
                "About −1, because random directions tend to point away from each other.",
                "It depends on the vectors' lengths.",
            ],
            "answer": 1,
            "notes": [
                "With centred random entries the cosine averages 0 in every dimension. (Vectors whose entries are all positive would give a positive average; that is the notebook's demo 7 exercise.)",
                "The cosine is an average of 1,000 small independent terms, so it concentrates around 0 with spread about 1/√1000 ≈ 0.03. Random directions in high dimensions are nearly orthogonal (Fig. 4, left). So a cosine of 0.3 between two embeddings is far from random, even though it looks small.",
                "Pointing in opposite directions is as unlikely as pointing in the same direction. The distribution is symmetric around 0.",
                "Cosine similarity divides out both lengths, so it only depends on the directions.",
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

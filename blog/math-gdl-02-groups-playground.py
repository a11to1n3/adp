import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium", app_title="Math for GDL, Part 2 · Playground")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Math for GDL, Part 2 · Playground

    This page runs Python in your browser. It is the interactive companion to
    [Groups, Symmetry, and Equivariance](../math-gdl-02-groups.html), which follows §1.2 of
    Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
    ([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

    Each section starts with a green box. It lists the claims from the post that were just
    checked with an `assert`. The controls under it let you break things on purpose.
    Predict what will happen first, then move the control.
    """)
    return


@app.cell
def _():
    from itertools import permutations, product

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 12})
    BLUE, RED = "#1d4ed8", "#b91c1c"


    def checks(*lines):
        """Green box listing claims whose asserts just passed."""
        return mo.callout(mo.md("\n".join(f"- ✓ {line}" for line in lines)), kind="success")


    def verdict(passed, yes, no):
        return mo.callout(mo.md(yes if passed else no), kind="success" if passed else "danger")
    return BLUE, RED, checks, mo, np, permutations, plt, product, verdict


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Groups by brute force

    A finite group is small enough to check by hand, or by a loop. `group_axioms` tries every
    pair and triple of elements and reports which of the four axioms hold.
    """)
    return


@app.cell
def _(permutations):
    def group_axioms(G, op, e):
        """Brute-force the four group axioms on a finite set G with operation op and identity e."""
        return {
            "closure": all(op(a, b) in G for a in G for b in G),
            "associativity": all(op(op(a, b), c) == op(a, op(b, c)) for a in G for b in G for c in G),
            "identity": all(op(e, a) == a == op(a, e) for a in G),
            "inverses": all(any(op(a, b) == e == op(b, a) for b in G) for a in G),
        }


    C4 = [0, 90, 180, 270]                                     # rotations of a square, in degrees
    rot = lambda a, b: (a + b) % 360                           # combine two rotations
    S3 = list(permutations(range(3)))                          # the 6 orderings of 3 items
    compose = lambda p, q: tuple(p[q[i]] for i in range(3))    # first q, then p
    inv = lambda p: tuple(sorted(range(3), key=lambda i: p[i]))
    S3_NAMES = {(0, 1, 2): "e", (1, 0, 2): "swap 0,1", (0, 2, 1): "swap 1,2",
                (2, 1, 0): "swap 0,2", (1, 2, 0): "cycle 0→1→2", (2, 0, 1): "cycle 0→2→1"}
    return C4, S3, S3_NAMES, compose, group_axioms, inv, rot


@app.cell
def _(C4, S3, checks, compose, group_axioms, np, rot):
    assert all(group_axioms(C4, rot, 0).values())
    assert all(rot(a, b) == rot(b, a) for a in C4 for b in C4)
    assert all(group_axioms(S3, compose, (0, 1, 2)).values())
    assert compose((0, 2, 1), (1, 0, 2)) != compose((1, 0, 2), (0, 2, 1))
    assert all(group_axioms([0, 180], rot, 0).values())


    def _Rx(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


    def _Ry(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


    _q = np.pi / 2
    assert not np.allclose(_Rx(_q) @ _Ry(_q), _Ry(_q) @ _Rx(_q))

    checks(
        "The four rotations of a square, $C_4$, form an abelian group.",
        "The six orderings of three items, $S_3$, form a group that is *not* abelian.",
        "$C_2 = \\{0°, 180°\\}$ is a subgroup of $C_4$.",
        "A quarter turn about the $x$-axis and one about the $y$-axis give different results "
        "in different orders, so rotations of 3D space are not abelian.",
    )
    return


@app.cell
def _(S3, S3_NAMES, mo):
    rule = mo.ui.dropdown(
        options={"(a + b) mod 360": "add", "(a − b) mod 360": "subtract", "max(a, b)": "max"},
        value="(a + b) mod 360",
        label="Combine two rotations a and b by",
    )
    _perms = {S3_NAMES[p]: p for p in S3}
    perm_g = mo.ui.dropdown(options=_perms, value="swap 0,1", label="g")
    perm_a = mo.ui.dropdown(options=_perms, value="swap 1,2", label="a")
    return perm_a, perm_g, rule


@app.cell(hide_code=True)
def _(C4, group_axioms, mo, rule, verdict):
    _op = {"add": lambda a, b: (a + b) % 360,
           "subtract": lambda a, b: (a - b) % 360,
           "max": max}[rule.value]
    _axioms = group_axioms(C4, _op, 0)
    _head = "| a ↓ &nbsp; b → | " + " | ".join(f"{b}°" for b in C4) + " |"
    _rows = [f"| **{a}°** | " + " | ".join(f"{_op(a, b)}°" for b in C4) + " |" for a in C4]
    _table = "\n".join([_head, "|---" * (len(C4) + 1) + "|"] + _rows)
    _list = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in _axioms.items())
    mo.vstack([
        mo.md("**Try it.** Each rule below fails a different axiom. Which one? Guess, then pick it."),
        rule,
        mo.hstack([mo.md(_table), mo.md(_list)], justify="start", gap=3),
        verdict(all(_axioms.values()),
                "A group, with identity 0°.",
                "Not a group, with 0° as the identity. The ✗ rows say which axioms fail."),
    ])
    return


@app.cell(hide_code=True)
def _(S3_NAMES, compose, mo, perm_a, perm_g):
    _ga = compose(perm_g.value, perm_a.value)
    _ag = compose(perm_a.value, perm_g.value)
    mo.vstack([
        mo.md("**Try it.** Pick two orderings of three items and compare both orders of "
              "composition. Can you find a pair of non-identity elements that commute?"),
        mo.hstack([perm_g, perm_a], justify="start", gap=2),
        mo.md(f"g ∘ a = **{S3_NAMES[_ga]}** &nbsp;&nbsp;·&nbsp;&nbsp; a ∘ g = **{S3_NAMES[_ag]}**"),
        mo.callout(mo.md("They commute." if _ga == _ag else "They do **not** commute: the order matters."),
                   kind="info" if _ga == _ag else "warn"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Homomorphisms

    A homomorphism is a map between groups that respects how elements combine. No controls
    here, just the checks.
    """)
    return


@app.cell
def _(C4, checks, np, rot):
    phi = {0: 0, 90: 1, 180: 2, 270: 3}                        # C4 -> Z4
    psi = {0: 0, 90: 180, 180: 0, 270: 180}                    # C4 -> C2
    assert all(phi[rot(a, b)] == (phi[a] + phi[b]) % 4 for a in C4 for b in C4)
    assert len(set(phi.values())) == 4
    assert all(psi[rot(a, b)] == rot(psi[a], psi[b]) for a in C4 for b in C4)
    assert len(set(psi.values())) < 4
    assert phi[0] == 0 and psi[0] == 0
    assert all(phi[(-a) % 360] == (-phi[a]) % 4 for a in C4)
    assert all(psi[(-a) % 360] == (-psi[a]) % 360 for a in C4)


    def _R2(deg):
        t = np.deg2rad(deg)
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


    assert all(np.allclose(_R2(rot(a, b)), _R2(a) @ _R2(b)) for a in C4 for b in C4)

    checks(
        "$\\varphi: C_4 \\to \\mathbb{Z}_4$ is a homomorphism and a bijection, so an isomorphism.",
        "$\\psi: C_4 \\to C_2$ is a homomorphism that is not injective.",
        "Both send the identity to the identity and inverses to inverses (Proposition 2).",
        "Sending each rotation to its $2\\times 2$ rotation matrix is a representation of $C_4$.",
    )
    return (psi,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Group actions, and why the inverse matters

    A group acts on functions by $(g\cdot f)(x) = f(g^{-1}\cdot x)$. The inverse looks like a
    typo the first time. Switch it off and watch which pairs $(g, a)$ break the rule
    $(g\circ a)\cdot f = g\cdot(a\cdot f)$.
    """)
    return


@app.cell
def _(C4, S3, checks, compose, inv, np, product, psi, rot):
    corners = "ABCD"                                           # corners of a square, counter-clockwise
    act_C4 = lambda g, v: corners[(corners.index(v) + g // 90) % 4]
    for _v in corners:
        assert act_C4(0, _v) == _v
        for _g, _a in product(C4, C4):
            assert act_C4(rot(_g, _a), _v) == act_C4(_g, act_C4(_a, _v))
    assert act_C4(90, "A") == "B" and act_C4(180, "A") == "C"
    assert all((psi[g] == 180) == (act_C4(g, "A") in "BD") for g in C4)

    apply = lambda p, x: p[x]
    act_with = lambda g, f: tuple(f[apply(inv(g), x)] for x in range(3))      # f(g^-1 . x)
    act_without = lambda g, f: tuple(f[apply(g, x)] for x in range(3))        # f(g . x)
    f3 = (1.0, 5.0, 2.0)


    def broken_pairs(act):
        """Pairs (g, a) where acting with g∘a differs from acting with a, then g."""
        return np.array([[act(compose(g, a), f3) != act(g, act(a, f3)) for a in S3] for g in S3])


    noncommuting = np.array([[compose(g, a) != compose(a, g) for a in S3] for g in S3])
    assert broken_pairs(act_with).sum() == 0
    assert (broken_pairs(act_without) == noncommuting).all() and noncommuting.sum() == 18
    assert all(act_without(g, act_without(a, f3)) == act_without(compose(a, g), f3) for g in S3 for a in S3)

    checks(
        "$C_4$ acts on the corners of a square, and $\\psi$ records whether a rotation swaps the diagonals.",
        "With the inverse, $S_3$ acts on functions: no pair breaks the rule.",
        "Without it, exactly the 18 non-commuting pairs break it, because the order of composition reverses.",
    )
    return act_C4, act_with, act_without, apply, broken_pairs, corners, noncommuting


@app.cell
def _(mo):
    use_inverse = mo.ui.switch(value=True, label="use the inverse: (g·f)(x) = f(g⁻¹·x)")
    return (use_inverse,)


@app.cell(hide_code=True)
def _(S3, S3_NAMES, act_with, act_without, broken_pairs, mo, noncommuting, plt, use_inverse, verdict):
    _broken = broken_pairs(act_with if use_inverse.value else act_without)
    _names = [S3_NAMES[p] for p in S3]
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    for _ax, _grid, _title in [(_axes[0], _broken, f"rule breaks: {_broken.sum()} pairs"),
                               (_axes[1], noncommuting, f"g, a don't commute: {noncommuting.sum()} pairs")]:
        _ax.imshow(_grid.astype(int), cmap="Reds", vmin=0, vmax=1.4)
        _ax.set_xticks(range(6), _names, rotation=40, ha="right", fontsize=9)
        _ax.set_yticks(range(6), _names, fontsize=9)
        _ax.set_xlabel("a")
        _ax.set_ylabel("g")
        _ax.set_title(_title, fontsize=12)
    mo.vstack([
        use_inverse,
        _fig,
        verdict(_broken.sum() == 0,
                "An action: every one of the 36 pairs obeys the rule.",
                "Not an action. The red cells on the left are exactly the red cells on the right."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Orbits, invariance, equivariance

    The running example: four weather stations, one temperature each. Reordering the stations
    is an action of $S_4$, the group of all $4! = 24$ orderings.
    """)
    return


@app.cell
def _(C4, act_C4, checks, corners, np, permutations):
    assert {act_C4(g, "A") for g in C4} == set(corners)
    temps = np.array([18.0, 12.0, 15.0, 9.0])                  # Aachen, Berlin, Cologne, Dresden
    S4 = list(permutations(range(4)))
    assert len({tuple(temps[np.argsort(p)]) for p in S4}) == 24

    permute = lambda p, t: t[np.argsort(p)]                    # (p.t)(x) = t(p^-1 x)
    _mean = lambda t: t.mean()                                 # invariant
    _center = lambda t: t - t.mean()                           # equivariant
    for _p in S4:
        _pt = permute(_p, temps)
        assert np.isclose(_mean(_pt), _mean(temps))
        assert np.allclose(_center(_pt), permute(_p, _center(temps)))
        assert np.allclose(np.abs(_center(_pt)), permute(_p, np.abs(_center(temps))))
        assert np.isclose(np.max(_center(_pt)), np.max(_center(temps)))

    checks(
        "The orbit of corner A under $C_4$ is all four corners.",
        "The orbit of the snapshot (18, 12, 15, 9) under $S_4$ has 24 points.",
        "The mean is invariant and centering is equivariant.",
        "Equivariant after equivariant is equivariant; invariant after equivariant is invariant (Proposition 3).",
    )
    return S4, permute


@app.cell
def _(mo):
    station_temps = mo.ui.array(
        [mo.ui.number(start=-20, stop=40, step=1, value=v, label=name)
         for name, v in [("Aachen", 18), ("Berlin", 12), ("Cologne", 15), ("Dresden", 9)]],
        label="Temperatures (°C)",
    )
    return (station_temps,)


@app.cell(hide_code=True)
def _(S4, mo, np, permute, station_temps):
    _t = np.array(station_temps.value, dtype=float)
    _orbit = sorted({tuple(permute(p, _t)) for p in S4}, reverse=True)
    _shown = "\n".join(f"- {tuple(int(v) for v in pt)}" for pt in _orbit[:6])
    _more = f"\n- … and {len(_orbit) - 6} more" if len(_orbit) > 6 else ""
    mo.vstack([
        mo.md("**Try it.** Make two stations report the same temperature. How many points does "
              "the orbit have now? Then make all four equal."),
        mo.hstack(station_temps.elements, justify="start", gap=1),
        mo.callout(mo.md(f"The orbit has **{len(_orbit)}** points. The mean is "
                         f"**{_t.mean():.2f} °C** at every one of them.\n\n{_shown}{_more}"),
                   kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Shift-equivariant linear maps are exactly convolutions

    Proposition 4 says a linear layer that commutes with shifts must be a circular convolution.
    The plot runs the same signal on a ring of 32 points through a layer in two orders:
    shift then layer (solid), and layer then shift (dashed). Equivariance means the curves coincide.
    """)
    return


@app.cell
def _(checks, np):
    _n = 8
    _P = np.roll(np.eye(_n), 1, axis=0)                        # cyclic shift: (P x)_i = x_{i-1}
    _A = np.kron(np.eye(_n), _P) - np.kron(_P.T, np.eye(_n))   # vec(PW - WP) = A vec(W)
    assert _n * _n - np.linalg.matrix_rank(_A) == _n           # n free numbers, not n^2
    _rng = np.random.default_rng(11)
    _c = _rng.normal(size=_n)
    _W = np.column_stack([np.roll(_c, j) for j in range(_n)])  # a circulant matrix
    assert np.allclose(_W @ _P, _P @ _W)
    _x = _rng.normal(size=_n)
    assert np.allclose(_W @ _x, [sum(_c[(i - j) % _n] * _x[j] for j in range(_n)) for i in range(_n)])

    _m = 6                                                     # a 6 x 6 grid that wraps around
    _Pr = np.kron(np.roll(np.eye(_m), 1, axis=0), np.eye(_m))
    _Pc = np.kron(np.eye(_m), np.roll(np.eye(_m), 1, axis=0))
    _A2 = np.vstack([np.kron(np.eye(_m * _m), S) - np.kron(S.T, np.eye(_m * _m)) for S in (_Pr, _Pc)])
    assert (_m * _m) ** 2 - np.linalg.matrix_rank(_A2) == _m * _m
    assert (224 * 224) ** 2 == 2_517_630_976

    checks(
        "On $\\mathbb{R}^8$ the linear maps that commute with the shift form an 8-dimensional space, "
        "and each one is a circular convolution.",
        "On a $6\\times 6$ grid that wraps around, they form a 36-dimensional space: one full-size filter.",
        "For a $224\\times 224$ image: 2,517,630,976 dense weights, 50,176 equivariant, 9 for a $3\\times 3$ filter.",
    )
    return


@app.cell
def _(mo):
    taps = mo.ui.array(
        [mo.ui.slider(-1.5, 1.5, step=0.1, value=v, label=name, show_value=True)
         for name, v in [("left", 0.5), ("centre", 1.0), ("right", -0.8)]],
        label="3 weights",
    )
    shift_by = mo.ui.slider(0, 31, step=1, value=6, label="shift by", show_value=True)
    layer_kind = mo.ui.dropdown(
        options={"convolution: the same 3 weights at every position": "conv",
                 "locally connected: 3 weights per position, not shared": "local",
                 "dense: 1,024 weights": "dense"},
        value="convolution: the same 3 weights at every position",
        label="layer",
    )
    return layer_kind, shift_by, taps


@app.cell(hide_code=True)
def _(BLUE, RED, layer_kind, mo, np, plt, shift_by, taps, verdict):
    _m = 32
    _grid = np.arange(_m)
    _signal = np.exp(-0.5 * ((_grid - 10) / 2.5) ** 2) + 0.6 * np.exp(-0.5 * ((_grid - 20) / 1.5) ** 2)
    _kernel = np.array(taps.value)
    _rng = np.random.default_rng(3)
    _local = _kernel[None, :] * (1 + 0.5 * _rng.normal(size=(_m, 3)))   # weights drift by position
    _Wd = _rng.normal(scale=0.3, size=(_m, _m))
    if layer_kind.value == "conv":
        _layer = lambda v: sum(_kernel[k] * np.roll(v, k - 1) for k in range(3))
    elif layer_kind.value == "local":
        _layer = lambda v: sum(_local[:, k] * np.roll(v, k - 1) for k in range(3))
    else:
        _layer = lambda v: _Wd @ v
    _shift = lambda v: np.roll(v, shift_by.value)
    _first, _second = _layer(_shift(_signal)), _layer(_signal)
    _gap = np.abs(_first - _shift(_second)).max()

    _fig, _ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    _ax.plot(_grid, _shift(_signal), color="0.75", lw=1.5, label="shifted input")
    _ax.plot(_grid, _first, color=BLUE, lw=2.6, label="shift, then layer")
    _ax.plot(_grid, _shift(_second), color=RED, lw=2.0, ls="--", label="layer, then shift")
    _ax.set_xlabel("position on the ring")
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.legend(frameon=False, fontsize=10, loc="upper right")
    mo.vstack([
        mo.md("**Try it.** Move the weights: does the convolution ever stop being equivariant? "
              "Then switch to the locally connected layer. It has the same 3-tap shape, but "
              "the weights are not shared. What breaks?"),
        layer_kind,
        mo.hstack([*taps.elements, shift_by], justify="start", gap=1, wrap=True),
        _fig,
        verdict(_gap < 1e-9,
                f"Equivariant: the curves agree (largest gap {_gap:.1e}).",
                f"Not equivariant: the curves differ by up to {_gap:.2f}."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · The review's group convolution formula

    The review proposes $(f\star\psi)(x) = \sum_{g\in G} f(g\cdot x)\,\psi(g^{-1})$ as a convolution
    for any group $G$ and claims it is equivariant. The post shows that it is equivariant only
    when $G$ is abelian. Here you can test it on random $f$ and $\psi$ and look at the largest gap.
    """)
    return


@app.cell
def _(C4, S3, act_C4, apply, checks, corners, inv, np):
    def gconv_gap(G, X, act, inverse, with_inverse, trials=20, seed=0):
        """Largest gap between conv(h.f) and h.conv(f) over random f, psi and every h in G."""
        r = np.random.default_rng(seed)
        move = inverse if with_inverse else (lambda h: h)     # (h.f)(x) = f(move(h) . x)
        worst = 0.0
        for _ in range(trials):
            f = {x: r.normal() for x in X}
            k = {g: r.normal() for g in G}
            conv = lambda fn: {x: sum(fn[act(g, x)] * k[inverse(g)] for g in G) for x in X}
            base = conv(f)
            for h in G:
                out = conv({x: f[act(move(h), x)] for x in X})
                worst = max(worst, max(abs(out[x] - base[act(move(h), x)]) for x in X))
        return worst


    GROUPS = {
        "C₈ turning the 8 corners of an octagon (abelian)":
            (list(range(8)), list(range(8)), lambda g, x: (g + x) % 8, lambda g: (-g) % 8),
        "C₄ turning the 4 corners of a square (abelian)":
            (C4, list(corners), act_C4, lambda g: (-g) % 360),
        "S₃ reordering 3 items (not abelian)":
            (S3, [0, 1, 2], apply, inv),
    }
    _names = list(GROUPS)
    for _wi in (True, False):
        assert gconv_gap(*GROUPS[_names[0]], _wi) < 1e-9
        assert gconv_gap(*GROUPS[_names[1]], _wi) < 1e-9
        assert gconv_gap(*GROUPS[_names[2]], _wi) > 1e-3

    checks(
        "Under both conventions for acting on functions, the formula is equivariant for $C_8$ and $C_4$.",
        "Under both conventions, it is not equivariant for $S_3$.",
    )
    return GROUPS, gconv_gap


@app.cell
def _(GROUPS, mo):
    group_pick = mo.ui.dropdown(options=list(GROUPS), value=list(GROUPS)[2], label="group")
    convention = mo.ui.switch(value=True, label="act with the inverse: (h·f)(x) = f(h⁻¹·x)")
    return convention, group_pick


@app.cell(hide_code=True)
def _(GROUPS, convention, gconv_gap, group_pick, mo, verdict):
    _gap = gconv_gap(*GROUPS[group_pick.value], convention.value)
    mo.vstack([
        mo.md("**Try it.** The post's derivation says the formula needs $\\psi(k^{-1}h^{-1}) = "
              "\\psi(h^{-1}k^{-1})$, which holds when the group is abelian. Does changing the "
              "convention rescue $S_3$?"),
        mo.hstack([group_pick, convention], justify="start", gap=2),
        verdict(_gap < 1e-9,
                f"Equivariant for this group: largest gap {_gap:.1e} over 20 random trials.",
                f"Not equivariant: conv(h·f) and h·conv(f) differ by up to {_gap:.2f}."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7 · An orbit through an equivariant network (Fig. 1)

    The post's first figure: rotate a letter F, pass it through one layer (a circular
    $3\times 3$ convolution, then ReLU), and sum the result. If the layer is equivariant,
    *layer then rotate* equals *rotate then layer*, and the sum never changes.
    """)
    return


@app.cell
def _(checks, np):
    F = np.zeros((9, 9))                                       # an asymmetric letter F
    F[1:8, 2] = 1
    F[1, 2:7] = 1
    F[4, 2:6] = 1


    def conv_relu(img, K):
        """Circular 3x3 convolution with K, then ReLU."""
        out = sum(K[i + 1, j + 1] * np.roll(img, (-i, -j), axis=(0, 1))
                  for i in (-1, 0, 1) for j in (-1, 0, 1))
        return np.maximum(out, 0.0)


    KERNELS = {
        "Laplacian (unchanged by a 90° turn)": np.array([[0.0, 1, 0], [1, -4, 1], [0, 1, 0]]),
        "blur (unchanged by a 90° turn)": np.ones((3, 3)) / 9,
        "edge detector (changes under a turn)": np.array([[0.0, 1, 0], [0, -2, 1], [0, 0, 0]]),
        "random weights": np.random.default_rng(5).normal(size=(3, 3)).round(2),
    }
    _K = KERNELS["Laplacian (unchanged by a 90° turn)"]
    for _k in range(4):
        assert np.allclose(conv_relu(np.rot90(F, _k), _K), np.rot90(conv_relu(F, _K), _k))
        assert np.isclose(conv_relu(np.rot90(F, _k), _K).sum(), conv_relu(F, _K).sum())

    checks(
        "With a kernel that looks the same after a 90° turn, the layer is $C_4$-equivariant.",
        "Summing its output is $C_4$-invariant: the sum is 30 for all four rotations.",
    )
    return F, KERNELS, conv_relu


@app.cell
def _(KERNELS, mo):
    kernel_pick = mo.ui.dropdown(options=list(KERNELS), value=list(KERNELS)[0], label="kernel")
    turns = mo.ui.slider(0, 3, step=1, value=1, label="quarter turns", show_value=True)
    return kernel_pick, turns


@app.cell(hide_code=True)
def _(F, KERNELS, conv_relu, kernel_pick, mo, np, plt, turns, verdict):
    _K = KERNELS[kernel_pick.value]
    _k = turns.value
    _a = conv_relu(np.rot90(F, _k), _K)                        # rotate, then layer
    _b = np.rot90(conv_relu(F, _K), _k)                        # layer, then rotate
    _gap = np.abs(_a - _b).max()
    _vmax = max(_a.max(), _b.max(), 1e-9)

    _fig, _axes = plt.subplots(1, 5, figsize=(12, 3.0), constrained_layout=True)
    _top = np.abs(_K).max()
    _axes[0].imshow(_K, cmap="RdBu", vmin=-_top, vmax=_top)
    for (_i, _j), _w in np.ndenumerate(_K):
        _axes[0].text(_j, _i, f"{_w:g}", ha="center", va="center", fontsize=10,
                      color="white" if abs(_w) > 0.6 * _top else "black")
    _axes[0].set_title("kernel", fontsize=11)
    _panels = [(np.rot90(F, _k), "Greys", 1, f"input, turned {90 * _k}°"),
               (_a, "Blues", _vmax, f"turn, then layer\nsum = {_a.sum():.2f}"),
               (_b, "Blues", _vmax, f"layer, then turn\nsum = {_b.sum():.2f}"),
               (np.abs(_a - _b), "Reds", _vmax, "difference")]
    for _ax, (_img, _cmap, _max, _title) in zip(_axes[1:], _panels):
        _ax.imshow(_img, cmap=_cmap, vmin=0, vmax=_max)
        _ax.set_title(_title, fontsize=11)
    for _ax in _axes:
        _ax.set_xticks([])
        _ax.set_yticks([])
    mo.vstack([
        mo.md("**Try it.** Which kernels keep the two middle panels identical at every turn? "
              "When equivariance fails, does the sum still stay the same?"),
        mo.hstack([kernel_pick, turns], justify="start", gap=2),
        _fig,
        verdict(_gap < 1e-9,
                "Equivariant at this turn: the feature map turns with the input.",
                f"Not equivariant at this turn: the feature maps differ by up to {_gap:.2f}."),
    ])
    return


@app.cell
def _(mo):
    # Each question: the prompt, four options, the index of the right one, and a note per option.
    # The note on the right option is the full explanation; the others say why that pick is wrong.
    QUIZ = [
        {
            "q": "In section 7, choose the edge detector and step through all four turns. The sum "
                 "is 15 every time, but the feature maps differ by up to 2. What can you conclude?",
            "options": [
                "The layer is equivariant after all, because the readout is invariant.",
                "An invariant final output does not prove that the layers are equivariant.",
                "The sum must be computed incorrectly.",
                "ReLU always destroys invariance.",
            ],
            "answer": 1,
            "notes": [
                "The difference panel says otherwise: rotating before the layer and rotating after "
                "it give different feature maps.",
                "The readout happens to stay at 15, while the layer underneath is not equivariant. "
                "A test on the final output alone cannot certify what happens inside. Try *random "
                "weights*: there even the sum changes.",
                "The sum is right. It is the same number for a different reason than equivariance.",
                "With the Laplacian kernel, ReLU is in the same layer and the sum stays invariant.",
            ],
        },
        {
            "q": "A strided layer keeps every second pixel. For which shifts of the input is the "
                 "downsampled result a shifted copy of the downsampled original?",
            "options": [
                "Every shift.",
                "Only shifts by an even number of pixels.",
                "Only shifts by an odd number of pixels.",
                "Only the zero shift.",
            ],
            "answer": 1,
            "notes": [
                "Shift by one pixel and the kept pixels are exactly the ones that were thrown "
                "away before. That is not a shift of the old output.",
                "A shift by two pixels becomes a shift by one after downsampling. So a strided layer "
                "is equivariant only to the even shifts, which form a subgroup. This is one reason a "
                "CNN's prediction can change when an image moves by a single pixel.",
                "An odd shift swaps which pixels are kept, so the output is not a shifted copy.",
                "Even shifts survive downsampling as shifts. Try it on paper with eight numbers.",
            ],
        },
        {
            "q": "Proposition 4 assumes the signal wraps around. Real CNNs pad image borders with "
                 "zeros instead. Where does shift-equivariance fail?",
            "options": [
                "Nowhere, because padding does not affect the convolution.",
                "Everywhere, because any padding destroys equivariance.",
                "Near the borders, where shifted content runs into the padding.",
                "Only at the centre of the image.",
            ],
            "answer": 2,
            "notes": [
                "Pixels near the border are computed partly from padding, so it does affect the "
                "result there.",
                "Away from the borders, every output still sees only real pixels and the same "
                "kernel, so equivariance holds there.",
                "Near the borders, shifted content runs into the padding and equivariance breaks. "
                "Since the padding is always at the edge, a deep network can use it to work out "
                "*where* in the image it is: exactly the absolute position that equivariance was "
                "meant to hide.",
                "The centre is the part least affected by the borders.",
            ],
        },
        {
            "q": "You are building a classifier for handwritten digits. Which statement is true?",
            "options": [
                "It should be invariant to all four rotations in C₄.",
                "Tilts of up to 10° form a group, so you can build invariance to them.",
                "Invariance to C₄ would make it unable to tell a 6 from a 9.",
                "Rotations can never change a digit's label.",
            ],
            "answer": 2,
            "notes": [
                "A 180° turn changes the label of a 6 (it becomes a 9), so the model must *not* "
                "ignore it.",
                "Closure fails: two 8° tilts make a 16° tilt, which is outside the set. Many real "
                "symmetries hold only approximately and do not form a group.",
                "A 6 turned by 180° is a 9, so a C₄-invariant model must give both the same label. "
                "A symmetry is only useful if it keeps the label fixed. Who chooses the group is a "
                "modelling decision.",
                "Turning a 6 by 180° gives a 9.",
            ],
        },
        {
            "q": "Data augmentation trains on random members of each orbit. An equivariant "
                 "architecture builds the symmetry in. What does the architecture give you that "
                 "augmentation does not?",
            "options": [
                "It requires no assumptions about the data.",
                "The symmetry holds exactly for every input, including inputs unlike the training data.",
                "Training can undo it if the symmetry turns out to be false.",
                "It removes the need for training data.",
            ],
            "answer": 1,
            "notes": [
                "Building in a symmetry *is* an assumption, and a strong one.",
                "Augmentation teaches the symmetry only approximately, near the data you trained on, "
                "and it costs extra training. Built-in equivariance is exact everywhere and needs "
                "fewer parameters. The price: if the symmetry is wrong, training cannot undo it.",
                "This is the architecture's weakness: the constraint is fixed, whatever the data says.",
                "The architecture removes the need to learn the symmetry, not the need to learn the "
                "task.",
            ],
        },
        {
            "q": "Section 6 showed that the review's formula fails for S₃. The standard fix makes "
                 "the convolution's output a function on the group G, not on the points X. Why "
                 "can a function on G carry more information?",
            "options": [
                "Because G always has fewer elements than X.",
                "Several group elements can move a point to the same place. A function on G also "
                "records which transformation got it there.",
                "Because functions on G are always invariant.",
                "It cannot. The change only makes the computation faster.",
            ],
            "answer": 1,
            "notes": [
                "Usually the opposite holds. S₃ has six elements but moves only three points.",
                "A function on X only records *where* features end up. A function on G also records "
                "*how* they got there, such as a feature's orientation. Group-equivariant CNNs (Cohen "
                "& Welling, cited in the post) are built this way.",
                "A function on G is equivariant, not invariant. G acts on it by moving its arguments.",
                "The output on G is larger, so the computation costs more, not less. The gain is the "
                "extra information.",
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

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium", app_title="Math for GDL, Part 1 · Playground")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Math for GDL, Part 1 · Playground

    This page runs Python in your browser. It is the interactive companion to
    [Sets, Maps, and the Hypothesis Class](../math-gdl-01-sets-maps.html), which follows §1.1 of
    Sáez de Ocáriz Borde & Bronstein, *Mathematical Foundations of Geometric Deep Learning*
    ([arXiv:2508.02723](https://arxiv.org/abs/2508.02723)).

    Each section starts with a green box. It lists the claims from the post that were just
    checked with an `assert`. The controls under it let you change the setup. Predict what
    will happen first, then move the control.
    """)
    return


@app.cell
def _():
    from collections import Counter
    from itertools import product

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 12})
    BLUE, RED = "#1d4ed8", "#b91c1c"
    STATIONS = ["aachen", "berlin", "cologne", "dresden"]


    def checks(*lines):
        """Green box listing claims whose asserts just passed."""
        return mo.callout(mo.md("\n".join(f"- ✓ {line}" for line in lines)), kind="success")


    def verdict(passed, yes, no):
        return mo.callout(mo.md(yes if passed else no), kind="success" if passed else "danger")
    return BLUE, Counter, RED, STATIONS, checks, mo, np, plt, product


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Maps: injective, surjective, image and codomain

    A map $f: X \to Y$ sends every station to exactly one label. It is *injective* when no two
    stations share a label, and *surjective* when every label in the codomain $Y$ is used.
    """)
    return


@app.cell
def _(STATIONS, checks, product):
    def is_injective(f):
        """No two inputs share an output."""
        return len(set(f.values())) == len(f)


    def is_surjective(f, codomain):
        """Every element of the codomain is actually hit."""
        return set(f.values()) == set(codomain)


    label = {"aachen": "warm", "berlin": "cold", "cologne": "warm", "dresden": "cold"}
    assert not is_injective(label)
    assert is_surjective(label, {"cold", "warm"})
    _image = set(label.values())
    assert _image <= {"cold", "warm"}
    assert is_surjective(label, {"cold", "warm"}) == (_image == {"cold", "warm"})
    for _values in product(["cold", "warm"], repeat=4):
        assert not is_injective(dict(zip(STATIONS, _values)))

    checks(
        "The labelling *warm, cold, warm, cold* is surjective onto {cold, warm} but not injective.",
        "Surjective means exactly that the image equals the codomain.",
        "All 16 maps from four stations to two labels fail to be injective (the pigeonhole principle).",
    )
    return is_injective, is_surjective


@app.cell
def _(STATIONS, mo):
    LABELS = ["cold", "mild", "warm", "hot"]
    station_labels = mo.ui.array(
        [mo.ui.dropdown(options=LABELS, value=v, label=s)
         for s, v in zip(STATIONS, ["warm", "cold", "warm", "cold"])],
    )
    codomain = mo.ui.multiselect(options=LABELS, value=["cold", "warm"], label="codomain Y")
    return LABELS, codomain, station_labels


@app.cell(hide_code=True)
def _(LABELS, STATIONS, codomain, is_injective, is_surjective, mo, station_labels):
    _f = dict(zip(STATIONS, station_labels.value))
    _Y = [y for y in LABELS if y in codomain.value]
    _image = [y for y in LABELS if y in _f.values()]
    _outside = sorted(set(_image) - set(_Y))
    if _outside:
        _box = mo.callout(mo.md(
            f"Not a map into this codomain: **{'** and **'.join(_outside)}** "
            f"{'is' if len(_outside) == 1 else 'are'} not in $Y$. "
            "Every output of a map must lie in its codomain."), kind="danger")
    else:
        _inj, _sur = is_injective(_f), is_surjective(_f, _Y)
        _kind = ("bijective" if _inj and _sur else "injective only" if _inj
                 else "surjective only" if _sur else "neither injective nor surjective")
        _box = mo.callout(mo.md(
            f"Injective: **{'yes' if _inj else 'no'}** · Surjective: **{'yes' if _sur else 'no'}** "
            f"· so the map is **{_kind}**."), kind="success" if _inj and _sur else "info")
    _head = "| | " + " | ".join(_Y) + " |"
    _rows = [f"| **{s}** | " + " | ".join("●" if _f[s] == y else "·" for y in _Y) + " |" for s in STATIONS]
    _graph = "\n".join([_head, "|---" * (len(_Y) + 1) + "|"] + _rows) if _Y else ""
    mo.vstack([
        mo.md("**Try it.** Can you make the map injective while $Y$ has only two labels? "
              "Add labels to $Y$ and find a bijection. Then add a label nobody uses: "
              "what happens to surjectivity?"),
        mo.hstack(station_labels.elements, justify="start", gap=1, wrap=True),
        codomain,
        mo.md(f"Image: **{{{', '.join(_image)}}}** &nbsp;·&nbsp; Codomain: **{{{', '.join(_Y)}}}**"),
        _box,
        mo.md("The graph of the map, as pairs in $X \\times Y$ (● = in the graph):\n\n" + _graph) if _Y else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Datasets live inside a Cartesian product

    The dataset {(aachen, warm), (berlin, cold), …} is a set of pairs, so it is a subset of
    $X \times Y$. It is the *graph* of the labelling map: each station appears exactly once.
    """)
    return


@app.cell
def _(Counter, STATIONS, checks, product):
    _label = {"aachen": "warm", "berlin": "cold", "cologne": "warm", "dresden": "cold"}
    _full = set(product(STATIONS, ["cold", "warm"]))
    assert len(_full) == 8
    _graph = {(s, _label[s]) for s in STATIONS}
    assert _graph <= _full
    assert all(Counter(s for s, _ in _graph)[s] == 1 for s in STATIONS)

    checks(
        "$|X \\times Y| = |X|\\cdot|Y| = 4 \\cdot 2 = 8$.",
        "The labelling's graph is a 4-pair subset of those 8 pairs, with each station exactly once.",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · A network is a composition of maps

    A two-layer network is $f_2 \circ f_1$ with $f_1: \mathbb{R}^2 \to \mathbb{R}^3$ and
    $f_2: \mathbb{R}^3 \to \mathbb{R}$. Composition needs the codomain of the first map to
    match the domain of the second.
    """)
    return


@app.cell
def _(checks, np):
    _rng = np.random.default_rng(11)
    W1, b1 = _rng.normal(size=(3, 2)), _rng.normal(size=3)
    W2, b2 = _rng.normal(size=(1, 3)), _rng.normal(size=1)
    f1 = lambda x: np.maximum(W1 @ x + b1, 0.0)                # f1 : R^2 -> R^3
    f2 = lambda h: W2 @ h + b2                                 # f2 : R^3 -> R^1


    def compose(g, f):
        """(g o f)(x) = g(f(x))."""
        return lambda x: g(f(x))


    network = compose(f2, f1)
    _x = _rng.normal(size=2)
    assert np.allclose(network(_x), f2(f1(_x)))
    _f3 = lambda y: np.tanh(y)
    assert np.allclose(compose(compose(_f3, f2), f1)(_x), compose(_f3, compose(f2, f1))(_x))

    checks(
        "The network is $f_2 \\circ f_1$: applying the composite equals applying $f_1$, then $f_2$.",
        "Composition is associative: $(f_3 \\circ f_2) \\circ f_1 = f_3 \\circ (f_2 \\circ f_1)$.",
    )
    return W1, W2, b1, b2, compose, f1, f2, network


@app.cell
def _(mo):
    order = mo.ui.radio(options=["f₂ ∘ f₁ (f₁ first)", "f₁ ∘ f₂ (f₂ first)"],
                        value="f₂ ∘ f₁ (f₁ first)", label="Order")
    return (order,)


@app.cell(hide_code=True)
def _(compose, f1, f2, mo, np, order):
    if order.value.startswith("f₂"):
        _x = np.array([0.5, -1.0])
        _box = mo.callout(mo.md(f"Input $x = (0.5, -1)$ in $\\mathbb{{R}}^2$ gives "
                                f"**{compose(f2, f1)(_x)[0]:.3f}**, a number."), kind="success")
    else:
        _x = np.array([0.5, -1.0, 2.0])
        try:
            compose(f1, f2)(_x)
            _box = mo.callout(mo.md("Unexpectedly ran."), kind="warn")
        except ValueError as _err:
            _box = mo.callout(mo.md(
                "Input $x = (0.5, -1, 2)$ goes into $f_2$ fine, but $f_2$ returns a number in "
                "$\\mathbb{R}^1$ while $f_1$ expects $\\mathbb{R}^2$. NumPy refuses:\n\n"
                f"`{str(_err)[:90]}…`"), kind="danger")
    mo.vstack([mo.md("**Try it.** Swap the order. Where exactly does it break?"), order, _box])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Many parameters, one function

    The map $\theta \mapsto f_\theta$ from parameters to functions is not injective. Reorder the
    three hidden units, or scale one unit's incoming weights by $c$ and its outgoing weight by
    $1/c$, and the parameters change while the function stays the same.
    """)
    return


@app.cell
def _(W1, W2, b1, b2, checks, compose, network, np):
    _rng = np.random.default_rng(0)
    _perm = np.array([2, 0, 1])
    _net_perm = compose(lambda h: W2[:, _perm] @ h + b2, lambda x: np.maximum(W1[_perm] @ x + b1[_perm], 0.0))
    assert not np.allclose(W1[_perm], W1)
    for _ in range(100):
        _z = _rng.normal(size=2)
        assert np.allclose(network(_z), _net_perm(_z))


    def rescaled(c, unit=0):
        """Scale one hidden unit's incoming weights and bias by c, its outgoing weight by 1/c."""
        W1s, b1s, W2s = W1.copy(), b1.copy(), W2.copy()
        W1s[unit], b1s[unit], W2s[:, unit] = c * W1[unit], c * b1[unit], W2[:, unit] / c
        return compose(lambda h: W2s @ h + b2, lambda x: np.maximum(W1s @ x + b1s, 0.0)), (W1s, b1s, W2s)


    for _c in (0.1, 2.5, 40.0):
        _net = rescaled(_c)[0]
        for _ in range(100):
            _z = _rng.normal(size=2)
            assert np.allclose(network(_z), _net(_z))

    checks(
        "Reordering the hidden units changes $W_1$ but not the function, at 100 random inputs.",
        "Scaling a hidden unit by $c \\in \\{0.1, 2.5, 40\\}$ (and its outgoing weight by $1/c$) "
        "leaves the function unchanged.",
    )
    return (rescaled,)


@app.cell
def _(mo):
    scale_c = mo.ui.slider(steps=[-4.0, -2.0, -1.0, -0.5, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0],
                           value=5.0, label="scale c", show_value=True)
    unit = mo.ui.radio(options={"unit 1": 0, "unit 2": 1, "unit 3": 2}, value="unit 1",
                       label="hidden unit", inline=True)
    return scale_c, unit


@app.cell(hide_code=True)
def _(BLUE, RED, W1, W2, b1, mo, network, np, plt, rescaled, scale_c, unit, verdict):
    _net, (_W1s, _b1s, _W2s) = rescaled(scale_c.value, unit.value)
    _t = np.linspace(-3, 3, 241)
    _line = np.stack([_t, 0.6 * _t + 0.3], axis=1)            # a straight path through input space
    _orig = np.array([network(p)[0] for p in _line])
    _new = np.array([_net(p)[0] for p in _line])
    _param_gap = np.sqrt(((_W1s - W1) ** 2).sum() + ((_b1s - b1) ** 2).sum() + ((_W2s - W2) ** 2).sum())
    _fn_gap = np.abs(_orig - _new).max()

    _fig, _ax = plt.subplots(figsize=(10, 3.4), constrained_layout=True)
    _ax.plot(_t, _orig, color=BLUE, lw=2.6, label="original network")
    _ax.plot(_t, _new, color=RED, lw=2.0, ls="--", label=f"unit {unit.value + 1} scaled by c = {scale_c.value:g}")
    _ax.set_xlabel("position t along the input path x = (t, 0.6 t + 0.3)")
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.legend(frameon=False, fontsize=10)
    mo.vstack([
        mo.md("**Try it.** For which values of $c$ do the curves stay on top of each other? "
              "ReLU satisfies $\\mathrm{relu}(cz) = c\\,\\mathrm{relu}(z)$ only for $c > 0$."),
        mo.hstack([scale_c, unit], justify="start", gap=3),
        _fig,
        verdict(_fn_gap < 1e-9,
                f"Same function: the parameters moved by {_param_gap:.2f}, the outputs by {_fn_gap:.1e}.",
                f"Different function: the parameters moved by {_param_gap:.2f} and the outputs by up to {_fn_gap:.2f}."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · The hypothesis class trade-off (Fig. 3)

    Draw five noisy samples of a quadratic, fit a polynomial of fixed degree by least squares,
    and repeat with fresh noise many times. *Bias²* measures how far the average fit is from
    the truth. *Variance* measures how much the fits scatter around their average. A small class
    cannot reach the truth; a large one chases the noise.
    """)
    return


@app.cell
def _(checks, np):
    def true_f(t):
        return 1.4 * t ** 2 - 0.3 * t - 0.4


    GRID = np.linspace(-1.15, 1.15, 200)


    def bias_variance(deg, n_points=5, noise=0.25, n_datasets=2000, seed=11):
        """Fit degree-deg polynomials to n_datasets noisy samples; return the fits, bias² and variance."""
        r = np.random.default_rng(seed)
        xs = np.linspace(-1.0, 1.0, n_points)
        inside = np.abs(GRID) <= 1.0                           # score only where there is data
        V = np.vander(xs, deg + 1)
        ys = true_f(xs)[None, :] + noise * r.normal(size=(n_datasets, n_points))
        coefs = np.linalg.lstsq(V, ys.T, rcond=None)[0]        # all fits in one solve
        curves = (np.vander(GRID, deg + 1) @ coefs).T
        bias2 = np.mean((curves.mean(axis=0) - true_f(GRID))[inside] ** 2)
        var = np.mean(curves.var(axis=0)[inside])
        return curves, xs, bias2, var


    _stats = {d: bias_variance(d)[2:] for d in (1, 3, 4)}
    (_b1, _v1), (_b3, _v3), (_b4, _v4) = _stats[1], _stats[3], _stats[4]
    assert _b1 > 10 * _b3 and _b3 < 1e-3 and _b4 < 1e-3
    assert _v1 < _v3 < _v4
    assert _b3 + _v3 < _b1 + _v1 and _b3 + _v3 < _b4 + _v4

    checks(
        "Lines have large bias; cubics and quartics contain the true quadratic, so their bias is near zero.",
        "Variance grows with the class: lines < cubics < quartics.",
        "The middle class, cubics, has the smallest total error of the three.",
        f"Totals over 2,000 datasets: lines {_b1 + _v1:.3f}, cubics {_b3 + _v3:.3f}, "
        f"quartics {_b4 + _v4:.3f}, as in Fig. 3 of the post.",
    )
    return GRID, bias_variance, true_f


@app.cell
def _(mo):
    n_points = mo.ui.slider(4, 12, step=1, value=5, label="samples per dataset", show_value=True)
    noise = mo.ui.slider(steps=[0.05, 0.1, 0.25, 0.5, 1.0], value=0.25, label="noise", show_value=True)
    return n_points, noise


@app.cell
def _(mo, n_points):
    degree = mo.ui.slider(0, n_points.value - 1, step=1, value=min(3, n_points.value - 1),
                          label="degree", show_value=True)
    return (degree,)


@app.cell(hide_code=True)
def _(BLUE, GRID, RED, bias_variance, degree, mo, n_points, noise, np, plt, true_f):
    _degs = list(range(n_points.value))
    _table = {d: bias_variance(d, n_points.value, noise.value, n_datasets=500)[2:] for d in _degs}
    _curves, _xs, _b, _v = bias_variance(degree.value, n_points.value, noise.value, n_datasets=500)

    _fig, (_ax, _ax2) = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.3, 1]})
    for _i, _c in enumerate(_curves[:20]):
        _ax.plot(GRID, _c, color=BLUE, alpha=0.35, lw=1.0, label="fits, one per dataset" if _i == 0 else None)
    _ax.plot(GRID, true_f(GRID), color="black", ls="--", lw=1.8, label="true function")
    _ax.plot(_xs, np.full_like(_xs, -1.35), "|", color=RED, ms=10, mew=2, label="input locations")
    _ax.set_ylim(-1.5, 3.0)
    _ax.set_title(f"degree {degree.value}: bias² = {_b:.3f}, variance = {_v:.3f}", fontsize=12)
    _ax.legend(frameon=False, fontsize=9, loc="upper left")
    _bias = np.array([_table[d][0] for d in _degs])
    _var = np.array([_table[d][1] for d in _degs])
    _ax2.plot(_degs, _bias, "o-", color="0.45", label="bias²")
    _ax2.plot(_degs, _var, "o-", color=BLUE, label="variance")
    _ax2.plot(_degs, _bias + _var, "o-", color=RED, lw=2.2, label="total")
    _ax2.axvline(degree.value, color="0.8", lw=6, zorder=0)
    _ax2.set_yscale("log")
    _ax2.set_xlabel("degree (size of the hypothesis class)")
    _ax2.legend(frameon=False, fontsize=9)
    for _a in (_ax, _ax2):
        _a.spines[["top", "right"]].set_visible(False)
    _best = _degs[int(np.argmin(_bias + _var))]
    mo.vstack([
        mo.md("**Try it.** The post compares degrees 1, 3 and 4. Which degree wins once every "
              "degree is allowed, and why that one? Now raise the noise, or add samples. Does the "
              "best degree move? (500 datasets per point, so expect small wobbles.)"),
        mo.hstack([degree, n_points, noise], justify="start", gap=2, wrap=True),
        _fig,
        mo.callout(mo.md(f"With {n_points.value} samples and noise {noise.value:g}, the smallest "
                         f"total error is at **degree {_best}**."), kind="info"),
    ])
    return


@app.cell
def _(mo):
    # Each question: the prompt, four options, the index of the right one, and a note per option.
    # The note on the right option is the full explanation; the others say why that pick is wrong.
    QUIZ = [
        {
            "q": "An ImageNet classifier maps every possible 224 × 224 colour image to one of 1,000 "
                 "labels. Which statement is true?",
            "options": [
                "It is injective, because a well-trained network never confuses two images.",
                "It cannot be injective: there are vastly more images than labels.",
                "It is injective as long as the training set has no duplicate images.",
                "Whether it is injective depends on how deep the network is.",
            ],
            "answer": 1,
            "notes": [
                "Injective means no two inputs share an output. Two different photos of the same "
                "cat should both map to *cat*.",
                "This is the pigeonhole argument from section 1, at a much larger scale. Merging "
                "inputs is the whole job of a classifier. The real question is *which* inputs to "
                "merge, and Part 2 gives one answer: those that differ only by a symmetry.",
                "Injectivity is about all possible inputs, not just the training set. And with "
                "1,000 labels, at most 1,000 inputs could have distinct outputs.",
                "No architecture can avoid the pigeonhole principle: the output set is simply too "
                "small.",
            ],
        },
        {
            "q": "In section 1, you add *hot* to the codomain Y, but no station is labelled *hot*. "
                 "What changes?",
            "options": [
                "Some of the map's outputs change.",
                "The map stops being injective.",
                "The map stops being surjective, even though every output stays the same.",
                "Nothing, because surjectivity depends only on the outputs.",
            ],
            "answer": 2,
            "notes": [
                "Every station keeps its label. Only the declared target set grew.",
                "Injectivity compares outputs with each other, and none of them changed.",
                "Surjective means the image equals the codomain, and now one label in the codomain "
                "is never reached. In this framework the codomain is part of the map's "
                "definition, so choosing Y is a modelling decision.",
                "Surjectivity compares the outputs with the codomain, so the codomain matters too.",
            ],
        },
        {
            "q": "In section 4, which change to the parameters is guaranteed to leave the network's "
                 "function unchanged?",
            "options": [
                "Multiply one hidden unit's incoming weights and bias by −2, and its outgoing weight by −1/2.",
                "Multiply one hidden unit's incoming weights and bias by 2.5, and its outgoing weight by 1/2.5.",
                "Multiply every weight and bias in the network by 2.5.",
                "Add 1 to every bias.",
            ],
            "answer": 1,
            "notes": [
                "ReLU only commutes with *positive* scaling: relu(−2z) is not −2 relu(z). Set c = −2 "
                "in section 4 and watch the curves split.",
                "Because relu(cz) = c relu(z) for c > 0, the factor 2.5 passes through the ReLU and "
                "the 1/2.5 on the way out cancels it. One function, infinitely many parameter settings.",
                "The two layers each scale the signal, so the output picks up a factor of about "
                "2.5 × 2.5, and the output bias is scaled too. The function changes.",
                "Shifting the hidden biases moves where each ReLU switches on, which changes the "
                "function.",
            ],
        },
        {
            "q": "You train the same architecture twice from different random seeds. Both networks "
                 "are accurate. You average their weights, and the result is poor. What is the most "
                 "likely reason?",
            "options": [
                "Averaging weights always destroys a ReLU network.",
                "One of the two networks must be overfitting.",
                "The two networks may store similar features in differently ordered hidden units, "
                "so averaging mixes unrelated units.",
                "The average has twice as many parameters as either network.",
            ],
            "answer": 2,
            "notes": [
                "Averaging can work well, for example between two networks fine-tuned from the same "
                "starting point. It fails when the two networks are not lined up.",
                "Both networks are accurate on their own, so overfitting doesn't explain why their "
                "average fails.",
                "Section 4 showed that reordering hidden units leaves the function unchanged. Two "
                "independent runs can land on differently ordered copies of similar solutions. Git "
                "Re-Basin, cited in the post, first finds the reordering that lines them up, then "
                "averages.",
                "The average has exactly as many parameters as each network.",
            ],
        },
        {
            "q": "In section 5, a quartic fitted to five points passes through every noisy point, "
                 "and its variance is the worst. Yet modern networks with far more parameters than "
                 "training examples often generalize well. Which explanation fits best?",
            "options": [
                "Bias and variance do not apply to neural networks.",
                "Large networks never fit their training data exactly.",
                "With more parameters than data points, many fits pass through every point, and "
                "the training algorithm's preferences decide which one you get.",
                "Noise disappears once a network has enough parameters.",
            ],
            "answer": 2,
            "notes": [
                "The decomposition into bias and variance holds for any model. What changes is how "
                "the variance behaves.",
                "Large networks often do fit their training data exactly, noisy labels included.",
                "Up to the slider's cap, least squares has exactly one solution. Beyond it there are "
                "infinitely many, and the algorithm picks one: gradient descent started from zero, "
                "for example, tends toward small-norm solutions. The hypothesis class alone no "
                "longer decides what you learn.",
                "The noise is in the data. No choice of model removes it.",
            ],
        },
        {
            "q": "You shuffle the order of the four stations. For which task should the model's "
                 "answer stay exactly the same?",
            "options": [
                "Predict the average temperature across the four stations.",
                "Label each station *cold* or *warm*.",
                "Predict Berlin's temperature tomorrow.",
                "All three.",
            ],
            "answer": 0,
            "notes": [
                "The average ignores order, so this task is *invariant* to shuffling. The other two "
                "behave differently: per-station labels should shuffle along with the stations "
                "(*equivariant*), and the Berlin forecast has no symmetry because Berlin is special. "
                "Same data, different symmetries. That is where "
                "[Part 2](../math-gdl-02-groups.html) begins.",
                "The labels should move with the stations they belong to. The answer changes, but "
                "in a predictable way: that is *equivariance*, not invariance.",
                "Berlin is a particular station. If shuffling puts different data in Berlin's slot, "
                "the forecast should change.",
                "Only one of the three tasks is unaffected by the shuffle.",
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

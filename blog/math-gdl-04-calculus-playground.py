import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium", app_title="Math for GDL, Part 4 · Playground")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Math for GDL, Part 4 · Playground

    This page runs Python in your browser. It is the interactive companion to
    [Slope, Flow, and Smoothness](../math-gdl-04-calculus.html), which follows §3 of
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

    plt.rcParams.update({"font.size": 12})
    BLUE, RED, GREY = "#1d4ed8", "#b91c1c", "#6b7280"


    def checks(*lines):
        """Green box listing claims whose asserts just passed."""
        return mo.callout(mo.md("\n".join(f"- ✓ {line}" for line in lines)), kind="success")


    def verdict(passed, yes, no):
        return mo.callout(mo.md(yes if passed else no), kind="success" if passed else "danger")
    return BLUE, GREY, RED, checks, mo, np, plt, verdict


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · The opening puzzle: units and gradient descent

    A linear model with two inputs, fitted by gradient descent with the best fixed step size.
    The second input can be recorded in different units, which rescales one column of the data.
    """)
    return


@app.cell
def _(checks, np):
    _rng = np.random.default_rng(4)
    n = 200
    X = _rng.normal(size=(n, 2))
    y = X @ np.array([2.0, -1.0]) + 0.1 * _rng.normal(size=n)


    def run_gd(Xs, precond=None, tol=1e-6, max_steps=10_000_000):
        """Best-fixed-step gradient descent on the quadratic loss, solved in closed form.

        In the eigenbasis of S = P^-1/2 H P^-1/2 each error component is multiplied by (1 - eta s_i)
        per step, so ||X e_t||^2 / n = sum_i s_i (1 - eta s_i)^(2t) z_i^2. Its first crossing of the
        tolerance is found by bisection. Returns (steps or None, kappa, (t values, excess losses))."""
        H = Xs.T @ Xs / n
        b = Xs.T @ y / n
        w_star = np.linalg.solve(H, b)
        Pd = np.eye(2) if precond is None else precond
        Ph = np.diag(1 / np.sqrt(np.diag(Pd)))                 # P is diagonal here
        S = Ph @ H @ Ph
        s_eig, V = np.linalg.eigh(S)
        eta = 2 / (s_eig.min() + s_eig.max())
        z0 = V.T @ np.linalg.solve(Ph, -w_star)                # error e_0 = 0 - w_star, mapped into z
        excess = lambda t: 0.5 * np.sum(s_eig * (1 - eta * s_eig) ** (2 * t) * z0 ** 2)
        target = 0.5 * (w_star @ H @ w_star) * tol ** 2
        if excess(max_steps) >= target:
            steps = None
        else:
            lo, hi = 0, max_steps
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if excess(mid) < target else (mid, hi)
            steps = hi
        ts = np.unique(np.geomspace(1, steps or 200_000, 300).astype(int))
        return steps, s_eig.max() / s_eig.min(), (ts, np.array([excess(t) for t in ts]))


    # Cross-check the closed form against a plain loop in metres.
    _H, _b = X.T @ X / n, X.T @ y / n
    _eta = 2 / sum(np.linalg.eigvalsh(_H)[[0, -1]])
    _w, _ws = np.zeros(2), np.linalg.solve(_H, _b)
    for _t in range(1, 50):
        _w = _w - _eta * (_H @ _w - _b)
        if np.linalg.norm(X @ (_w - _ws)) / np.linalg.norm(X @ _ws) < 1e-6:
            break
    assert _t == 7


    UNITS = {"metres": 1, "decimetres": 10, "centimetres": 100, "millimetres": 1000}
    _steps = {k: run_gd(X * np.array([1, s]))[0] for k, s in UNITS.items()}
    assert _steps["metres"] == 7 and _steps["decimetres"] == 571 and _steps["centimetres"] == 57_001
    _diag = {k: run_gd(X * [1, s], precond=np.diag(np.diag((X * [1, s]).T @ (X * [1, s]) / n)))[0]
             for k, s in UNITS.items()}
    assert set(_diag.values()) == {5}
    checks(
        "Best-step gradient descent needs 7 steps in metres, 571 in decimetres, 57,001 in centimetres.",
        "Dividing each partial derivative by its own curvature brings every unit back to 5 steps.",
    )
    return UNITS, X, n, run_gd, y


@app.cell
def _(mo):
    unit_pick = mo.ui.dropdown(options=["metres", "decimetres", "centimetres", "millimetres"], value="centimetres",
                               label="unit of the second input")
    rescale = mo.ui.switch(value=False, label="rescale each coordinate by its curvature")
    correlate = mo.ui.slider(0, 0.99, step=0.01, value=0, label="correlation between the inputs",
                             show_value=True)
    mo.vstack([mo.hstack([unit_pick, rescale], justify="start"), correlate])
    return correlate, rescale, unit_pick


@app.cell(hide_code=True)
def _(BLUE, RED, UNITS, X, correlate, mo, n, np, plt, rescale, run_gd, unit_pick):
    _c = correlate.value
    _Xc = X.copy()
    _Xc[:, 1] = _c * X[:, 0] + np.sqrt(1 - _c ** 2) * X[:, 1]
    _Xs = _Xc * np.array([1, UNITS[unit_pick.value]])
    _P = np.diag(np.diag(_Xs.T @ _Xs / n)) if rescale.value else None
    _steps, _kappa, (_ts, _losses) = run_gd(_Xs, precond=_P)
    _fig, _ax = plt.subplots(figsize=(7, 3), constrained_layout=True)
    _ax.loglog(_ts, _losses + 1e-18, color=RED if _P is None else BLUE, lw=2)
    _ax.set_xlabel("step"); _ax.set_ylabel("loss above minimum"); _ax.set_ylim(1e-14, 10)
    _txt = "more than 10,000,000" if _steps is None else f"{_steps:,}"
    mo.vstack([
        _fig,
        mo.md(f"**{_txt} steps.** Curvature ratio κ = {_kappa:,.1f}"
              + ("" if _P is None else " (after rescaling)") + "."),
        mo.callout(mo.md(
            "**Try it.** Turn on rescaling: every unit drops to 5 steps. Now raise the correlation to 0.95 "
            "with rescaling on. Why can't per-coordinate scaling fix a long axis that runs diagonally?"),
            kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Which way is downhill?

    The gradient is the vector an inner product assigns to the derivative. With
    $\langle u, v\rangle_M = u^\top M v$ it is $M^{-1} g$, where $g$ is the vector of partial derivatives.
    Steepest descent also depends on the norm used to measure a unit step.
    """)
    return


@app.cell
def _(checks, np):
    _rng = np.random.default_rng(1)
    g_demo = np.array([0.8, -0.3])
    _M = np.array([[1.0, 0.0], [0.0, 9.0]])
    for _ in range(50):
        _d = _rng.normal(size=2)
        assert np.isclose(np.linalg.solve(_M, g_demo) @ _M @ _d, g_demo @ _d)


    def unit_ball(p, k=40_001):
        t = np.linspace(0, 2 * np.pi, k)
        c = np.stack([np.cos(t), np.sin(t)], axis=1)
        if p == np.inf:
            return c / np.abs(c).max(axis=1, keepdims=True)
        return c / (np.abs(c) ** p).sum(axis=1, keepdims=True) ** (1 / p)


    _b = unit_ball(np.inf)
    assert np.allclose(_b[np.argmin(_b @ g_demo)], -np.sign(g_demo), atol=1e-3)
    _b = unit_ball(1)
    assert np.allclose(_b[np.argmin(_b @ g_demo)], [-1, 0], atol=1e-3)
    checks(
        "With ⟨u, v⟩_M = uᵀ M v, the vector M⁻¹ g reproduces every directional derivative.",
        "Steepest unit step: −g/‖g‖ for L2, −sign(g) for L∞, a single coordinate for L1.",
    )
    return (unit_ball,)


@app.cell
def _(mo, np):
    g_angle = mo.ui.slider(0, 355, step=5, value=340, label="direction of the gradient (degrees)",
                           show_value=True)
    m22 = mo.ui.slider(steps=[0.25, 0.5, 1, 2, 4, 9, 25], value=9, label="M = diag(1, m), m =",
                       show_value=True)
    norm_pick = mo.ui.dropdown(options={"L2": 2, "L∞": np.inf, "L1": 1}, value="L2",
                               label="norm for steepest descent")
    mo.hstack([g_angle, m22, norm_pick], justify="start")
    return g_angle, m22, norm_pick


@app.cell(hide_code=True)
def _(BLUE, GREY, RED, g_angle, m22, mo, norm_pick, np, plt, unit_ball):
    _t = np.deg2rad(g_angle.value)
    _g = 0.85 * np.array([np.cos(_t), np.sin(_t)])
    _M = np.diag([1.0, m22.value])
    _gM = np.linalg.solve(_M, _g)
    _ball = unit_ball(norm_pick.value)
    _step = _ball[np.argmin(_ball @ _g)]
    _ang = np.degrees(np.arccos(np.clip(_gM @ _g / np.linalg.norm(_gM) / np.linalg.norm(_g), -1, 1)))
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(8, 3.6), constrained_layout=True)
    for _ax in (_a1, _a2):
        _ax.set_aspect("equal"); _ax.set_xlim(-1.3, 1.3); _ax.set_ylim(-1.3, 1.3)
        _ax.axhline(0, color=GREY, lw=0.5); _ax.axvline(0, color=GREY, lw=0.5)
    _a1.annotate("", xy=_g, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2))
    _a1.annotate("", xy=_gM / max(1, np.linalg.norm(_gM) / 1.2), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4))
    _a1.set_title("partials (grey) vs gradient for M (blue)", fontsize=11)
    _a2.fill(*_ball.T, color=BLUE, alpha=0.1); _a2.plot(*_ball.T, color=BLUE, lw=1.8)
    _a2.annotate("", xy=_g, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2))
    _a2.annotate("", xy=_step, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.4))
    _a2.set_title(f"steepest unit step, {norm_pick.selected_key}", fontsize=11)
    mo.vstack([
        _fig,
        mo.md(f"The gradient for M = diag(1, {m22.value}) is turned by **{_ang:.1f}°** from the vector of partials."),
        mo.callout(mo.md(
            "**Try it.** For which gradient directions does L∞ steepest descent agree with L2? "
            "(Hint: look at the diagonals.) For L1, find a direction where two corners tie."),
            kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Finite differences in floating point

    Truncation error shrinks with $h$; rounding error grows like $1/h$. The best $h$ sits in between.
    """)
    return


@app.cell
def _(checks, np):
    HS = np.logspace(-15, -1, 141)


    def fd_errors(func, dfunc, x0):
        fwd = np.abs((func(x0 + HS) - func(x0)) / HS - dfunc(x0))
        ctr = np.abs((func(x0 + HS) - func(x0 - HS)) / (2 * HS) - dfunc(x0))
        return fwd, ctr


    _fwd, _ctr = fd_errors(np.sin, np.cos, 1.0)
    assert 1e-9 <= HS[np.argmin(_fwd)] <= 1e-7 and 1e-6 <= HS[np.argmin(_ctr)] <= 1e-4
    checks("For sin at 1: best h a few times 1e-9 (forward) and 1e-6 (central); both fail badly at h = 1e-15.")
    return HS, fd_errors


@app.cell
def _(mo):
    fd_func = mo.ui.dropdown(options=["sin", "exp", "x³"], value="sin", label="function")
    fd_x = mo.ui.slider(0.1, 3.0, step=0.1, value=1.0, label="at x =", show_value=True)
    mo.hstack([fd_func, fd_x], justify="start")
    return fd_func, fd_x


@app.cell(hide_code=True)
def _(BLUE, HS, RED, fd_errors, fd_func, fd_x, mo, np, plt):
    _f, _df = {"sin": (np.sin, np.cos), "exp": (np.exp, np.exp),
               "x³": (lambda x: x ** 3, lambda x: 3 * x ** 2)}[fd_func.value]
    _fwd, _ctr = fd_errors(_f, _df, fd_x.value)
    _fig, _ax = plt.subplots(figsize=(7, 3), constrained_layout=True)
    _ax.loglog(HS, _fwd + 1e-18, color=RED, lw=2, label="forward")
    _ax.loglog(HS, _ctr + 1e-18, color=BLUE, lw=2, label="central")
    _ax.set_ylim(1e-15, 10); _ax.set_xlabel("h"); _ax.legend(frameon=False)
    mo.vstack([
        _fig,
        mo.md(f"Best h: **{HS[np.argmin(_fwd)]:.0e}** (forward, error {_fwd.min():.0e}), "
              f"**{HS[np.argmin(_ctr)]:.0e}** (central, error {_ctr.min():.0e})."),
        mo.callout(mo.md("**Try it.** Pick x³. Why does the central difference become almost exact for "
                         "large h? (Hint: what is the third derivative of x³?)"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Divergence, and why the boundary term matters

    On the unit square, $\langle \nabla f, F\rangle = -\langle f, \operatorname{div} F\rangle$ plus a
    boundary term, which vanishes when $f = 0$ on the boundary.
    """)
    return


@app.cell
def _(checks, np):
    _u = np.linspace(0, 1, 1201)
    XX, YY = np.meshgrid(_u, _u, indexing="ij")
    U = _u


    def integral(Z):
        return np.trapezoid(np.trapezoid(Z, U, axis=1), U)


    assert np.isclose(integral(3 * XX), 1.5)
    _f = np.sin(np.pi * XX) * np.sin(np.pi * YY)
    _fx, _fy = np.pi * np.cos(np.pi * XX) * np.sin(np.pi * YY), np.pi * np.sin(np.pi * XX) * np.cos(np.pi * YY)
    _F1, _F2 = XX ** 2 + YY, np.cos(XX * YY)
    _div = 2 * XX - XX * np.sin(XX * YY)
    assert abs(integral(_fx * _F1 + _fy * _F2) + integral(_f * _div)) < 1e-5
    assert np.isclose(integral(_f * (-2 * np.pi ** 2 * _f)), -np.pi ** 2 / 2, atol=1e-5)
    checks(
        "Divergence theorem for F = (x², xy): both sides equal 3/2.",
        "⟨∇f, F⟩ = −⟨f, div F⟩ when f vanishes on the boundary.",
        "Dirichlet energy sign: ⟨f, Δf⟩ = −π²/2 for f = sin(πx) sin(πy).",
    )
    return XX, YY, integral


@app.cell
def _(mo):
    f_pick = mo.ui.dropdown(options=["sin(πx) sin(πy)  (zero on the boundary)", "1 + x", "x y"],
                            value="sin(πx) sin(πy)  (zero on the boundary)", label="f")
    f_pick
    return (f_pick,)


@app.cell(hide_code=True)
def _(XX, YY, f_pick, integral, mo, np, verdict):
    _fs = {
        "sin(πx) sin(πy)  (zero on the boundary)": (np.sin(np.pi * XX) * np.sin(np.pi * YY),
                                                     np.pi * np.cos(np.pi * XX) * np.sin(np.pi * YY),
                                                     np.pi * np.sin(np.pi * XX) * np.cos(np.pi * YY)),
        "1 + x": (1 + XX, np.ones_like(XX), np.zeros_like(XX)),
        "x y": (XX * YY, YY, XX),
    }
    _f, _fx, _fy = _fs[f_pick.value]
    _F1, _F2 = XX ** 2 + YY, np.cos(XX * YY)
    _div = 2 * XX - XX * np.sin(XX * YY)
    _lhs, _rhs = integral(_fx * _F1 + _fy * _F2), -integral(_f * _div)
    mo.vstack([
        mo.md(f"For F = (x² + y, cos xy): ⟨∇f, F⟩ = **{_lhs:.4f}**, −⟨f, div F⟩ = **{_rhs:.4f}**, "
              f"difference **{_lhs - _rhs:.4f}** (the boundary term)."),
        verdict(abs(_lhs - _rhs) < 1e-4, "The boundary term vanishes: gradient and −divergence are adjoint here.",
                "The two sides differ: f is not zero on the boundary, so the boundary term survives."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Heat flow and the Laplacian

    $f \leftarrow f + a\,\Delta f$ with the five-point stencil (Part 2's kernel). Each step pulls
    every pixel towards the average of its neighbours.
    """)
    return


@app.cell
def _(checks, np):
    K5 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
    IMG = np.zeros((32, 32))
    IMG[8:25, 11:13] = 1; IMG[8:10, 11:21] = 1; IMG[15:17, 11:19] = 1


    def lap_grid(Z):
        return sum(K5[i + 1, j + 1] * np.roll(Z, (-i, -j), axis=(0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1))


    def dirichlet(Z):
        return np.sum((np.roll(Z, -1, 0) - Z) ** 2) + np.sum((np.roll(Z, -1, 1) - Z) ** 2)


    _Z, _e = IMG.copy(), [dirichlet(IMG)]
    for _ in range(50):
        _Z = _Z + 0.2 * lap_grid(_Z)
        _e.append(dirichlet(_Z))
    assert all(b < a for a, b in zip(_e, _e[1:])) and np.isclose(_Z.sum(), IMG.sum())
    checks("With step 0.2, the Dirichlet energy falls at every step and total brightness is conserved.")
    return IMG, dirichlet, lap_grid


@app.cell
def _(mo):
    heat_a = mo.ui.slider(steps=[0.05, 0.1, 0.2, 0.25, 0.26, 0.3], value=0.2, label="step a", show_value=True)
    heat_t = mo.ui.slider(0, 200, step=5, value=25, label="number of steps", show_value=True)
    mo.hstack([heat_a, heat_t], justify="start")
    return heat_a, heat_t


@app.cell(hide_code=True)
def _(BLUE, IMG, dirichlet, heat_a, heat_t, lap_grid, mo, np, plt, verdict):
    _Z, _e = IMG.copy(), [dirichlet(IMG)]
    for _ in range(heat_t.value):
        _Z = _Z + heat_a.value * lap_grid(_Z)
        _e.append(dirichlet(_Z))
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(8, 3.2), constrained_layout=True)
    _a1.imshow(np.clip(_Z, -1, 2), cmap="Greys", vmin=0, vmax=1); _a1.set_xticks([]); _a1.set_yticks([])
    _a2.semilogy(np.maximum(_e, 1e-12), color=BLUE, lw=2); _a2.set_xlabel("step"); _a2.set_title("Dirichlet energy")
    _ok = np.isfinite(_e[-1]) and _e[-1] <= _e[0]
    mo.vstack([
        _fig,
        verdict(_ok, f"Stable: energy {_e[0]:.1f} → {_e[-1]:.3g}.",
                f"Unstable: energy {_e[0]:.1f} → {_e[-1]:.3g}. Steps above 1/4 amplify the checkerboard pattern."),
        mo.callout(mo.md("**Try it.** Compare a = 0.25 and a = 0.26 at 200 steps. Which pixel pattern grows, "
                         "and why does its factor per step equal 1 − 8a?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Gradient descent on a quadratic

    $\mathcal{L}(w) = \tfrac12 (w_1^2 + \kappa\, w_2^2)$. Gradient descent is stable exactly when
    $\eta < 2/L$, here $2/\kappa$, and the best fixed step contracts by $(\kappa-1)/(\kappa+1)$ per step.
    """)
    return


@app.cell
def _(checks, np):
    def gd_quad(kappa, eta, steps=200):
        H = np.diag([1.0, kappa])
        w, path = np.array([1.0, 1.0]), [np.array([1.0, 1.0])]
        for _ in range(steps):
            w = w - eta * H @ w
            path.append(w.copy())
        return np.array(path)


    assert np.linalg.norm(gd_quad(25, 1.9 / 25)[-1]) < 1e-3
    assert np.linalg.norm(gd_quad(25, 2.1 / 25)[-1]) > 1e3
    assert np.linalg.norm(gd_quad(25, 2.5 / 25, 20)[-1]) > np.linalg.norm([1, 1])
    checks("κ = 25: η = 1.9/25 converges, η = 2.1/25 diverges, and η = 2.5/25 grows within 20 steps.")
    return (gd_quad,)


@app.cell
def _(mo):
    q_kappa = mo.ui.slider(steps=[1, 2, 5, 10, 25, 100], value=25, label="κ", show_value=True)
    q_eta = mo.ui.slider(0.1, 2.4, step=0.1, value=1.0, label="η × κ (stable below 2)",
                         show_value=True)
    mo.hstack([q_kappa, q_eta], justify="start")
    return q_eta, q_kappa


@app.cell(hide_code=True)
def _(GREY, RED, gd_quad, mo, np, plt, q_eta, q_kappa, verdict):
    _k = q_kappa.value
    _eta = q_eta.value / _k
    _path = gd_quad(_k, _eta, 60)
    _fig, _ax = plt.subplots(figsize=(5.5, 3.4), constrained_layout=True)
    _t = np.linspace(0, 2 * np.pi, 200)
    for _c in [0.05, 0.2, 0.5, 1.0, 2.0]:
        _ax.plot(np.sqrt(2 * _c) * np.cos(_t), np.sqrt(2 * _c / _k) * np.sin(_t), color=GREY, lw=0.6)
    _ax.plot(*np.clip(_path, -3, 3).T, "o-", color=RED, ms=2.5, lw=1)
    _ax.set_xlim(-1.6, 1.6); _ax.set_ylim(-1.6, 1.6); _ax.set_aspect("equal")
    _stable = np.linalg.norm(_path[-1]) < np.linalg.norm(_path[0])
    mo.vstack([
        _fig,
        verdict(_stable, f"η = {_eta:.3g}: converging. Stability needs η < 2/κ = {2 / _k:.3g}.",
                f"η = {_eta:.3g}: diverging, since η > 2/κ = {2 / _k:.3g}."),
        mo.callout(mo.md("**Try it.** At κ = 100, which η reaches the minimum fastest? Compare your answer "
                         "with 2/(1 + κ)."), kind="info"),
    ])
    return


@app.cell
def _(mo):
    # Each question: the prompt, four options, the index of the right one, and a note per option.
    # The note on the right option is the full explanation; the others say why that pick is wrong.
    QUIZ = [
        {
            "q": "Standardizing inputs (mean 0, similar variance) is routine before training. Why does it speed up gradient descent?",
            "options": [
                "It moves the minimum of the loss closer to the starting point.",
                "It makes the curvature of the loss similar along different weights, so one step size suits every direction.",
                "It makes the loss convex.",
                "It reduces the number of parameters gradient descent has to update.",
            ],
            "answer": 1,
            "notes": [
                "Rescaling an input rescales its weight by the same factor, so the minimum moves in the coordinates but the predictions at the minimum do not change.",
                "Gradient descent needs about (κ/2) ln(1/ε) steps, where κ is the ratio of the largest to smallest curvature. Recording one input in centimetres instead of metres multiplies its curvature by 10⁴ and the step count from 7 to 57,001; standardizing undoes that. LeCun et al. (1998) recommend it for exactly this reason.",
                "For least squares the loss is convex in any units. Standardizing changes its shape, not its convexity.",
                "The number of weights is the same; only their scale changes.",
            ],
        },
        {
            "q": "A colleague checks gradients with forward differences and h = 1e-15, and the numbers look like noise. What went wrong?",
            "options": [
                "Truncation error grows as h shrinks.",
                "Floating-point numbers cannot store 1e-15.",
                "f(x + h) and f(x) agree in almost every stored digit, so their difference is mostly rounding error, and dividing by tiny h magnifies it.",
                "The derivative is not defined at that point.",
            ],
            "answer": 2,
            "notes": [
                "Truncation error shrinks with h: like h for forward differences, like h² for central ones. The trouble at tiny h is the other kind of error.",
                "1e-15 is easily representable; what is lost is the precision of x + h relative to x.",
                "Double precision keeps about 16 significant digits. At h = 1e-15 the difference f(x+h) − f(x) has only a digit or so of signal, and both differences are wrong in the second digit for sin at 1. Central differences with h ≈ 1e-5 do far better (Fig. 3).",
                "sin is differentiable everywhere; the method, not the function, fails.",
            ],
        },
        {
            "q": "A 32-layer graph convolutional network produces nearly identical features at every node. Which idea from this post explains it?",
            "options": [
                "Each layer is a step of Laplacian smoothing, and repeated smoothing drives the Dirichlet energy towards zero.",
                "The divergence theorem forces features to be conserved.",
                "The network's Lipschitz constant grows with depth.",
                "Finite-difference errors accumulate across layers.",
            ],
            "answer": 0,
            "notes": [
                "A graph convolution averages each node with its neighbours, a form of Laplacian smoothing (Li et al. 2018). Like heat flow on the F in Fig. 4, each step lowers the Dirichlet energy, and after many steps the features approach a constant. This is called oversmoothing.",
                "Conservation is about the total, not about every node becoming equal. Heat flow conserves total brightness and still blurs the F away.",
                "A large Lipschitz constant would make outputs more sensitive to inputs, the opposite of features collapsing together.",
                "Networks compute exact (up to rounding) derivatives by backpropagation; no finite differences are involved.",
            ],
        },
        {
            "q": "On a quadratic loss whose largest curvature is L, you set the learning rate to η = 2.5 / L. What happens?",
            "options": [
                "Gradient descent converges, just more slowly.",
                "Gradient descent converges faster, because the steps are bigger.",
                "It oscillates around the minimum but still converges.",
                "It diverges: along the direction of largest curvature the error is multiplied by 1 − ηL = −1.5 at every step.",
            ],
            "answer": 3,
            "notes": [
                "Stability needs η < 2/L; 2.5/L is past the edge.",
                "Bigger steps help only up to 2/L. Beyond that, each step overshoots by more than it corrects.",
                "Between 1/L and 2/L you do get oscillation that still converges. At 2.5/L the oscillation grows.",
                "Along an eigenvector with curvature λ, gradient descent multiplies the error by 1 − ηλ. For λ = L that is −1.5, so the error flips sign and grows by half each step (Proposition 5). The playground's last section shows it.",
            ],
        },
        {
            "q": "signSGD moves every weight by the same amount ±η, in the direction of its partial derivative. What is it doing geometrically?",
            "options": [
                "Steepest descent when step length is measured with the L1 norm.",
                "Steepest descent when step length is measured with the L∞ norm.",
                "Plain gradient descent with a smaller learning rate.",
                "Newton's method with a diagonal Hessian.",
            ],
            "answer": 1,
            "notes": [
                "Under L1 the steepest unit step moves only the coordinate with the largest partial derivative (Fig. 2, right).",
                "The L∞ unit ball is a cube, and the linear function ⟨g, d⟩ is smallest at the corner −sign(g): every coordinate moves by the same amount (Fig. 2, middle). Which descent is right depends on which norm on the weights you trust.",
                "Plain gradient descent moves each weight in proportion to its partial derivative, not by the same amount.",
                "Newton's method divides by curvature; signSGD ignores the size of each partial derivative altogether.",
            ],
        },
        {
            "q": "Why do deep learning frameworks use reverse-mode differentiation (backpropagation) rather than computing one directional derivative per weight?",
            "options": [
                "Reverse mode is more accurate.",
                "Forward-mode differentiation cannot handle ReLU.",
                "The loss is a single number, so one backward pass of vector–Jacobian products yields every partial derivative, at a small multiple of the cost of evaluating the loss.",
                "Backpropagation does not need the chain rule.",
            ],
            "answer": 2,
            "notes": [
                "Both modes compute exact derivatives up to rounding; the difference is cost.",
                "Forward mode handles ReLU fine (its derivative is 0 or 1 away from 0).",
                "The Jacobian of a scalar loss is a single row. Starting from the loss end, each layer multiplies a row vector by its Jacobian, so one pass gives the whole gradient, however many weights there are (Baydin et al. 2018). Directional derivatives would need one pass per weight: for central differences, 2 per weight.",
                "Backpropagation is the chain rule (Proposition 2), evaluated from the output end.",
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

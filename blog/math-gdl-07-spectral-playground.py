import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium", app_title="Math for GDL, Part 7 · Playground")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Math for GDL, Part 7 · Playground

    This page runs Python in your browser. It is the interactive companion to
    [The Blur You Cannot Undo](../math-gdl-07-spectral.html), which follows §5 and §6 of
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
    from fractions import Fraction

    plt.rcParams.update({"font.size": 12})
    BLUE, RED, GREEN, GREY, INK = "#1d4ed8", "#b91c1c", "#15803d", "#6b7280", "#111827"


    def checks(*lines):
        """Green box listing claims whose asserts just passed."""
        return mo.callout(mo.md("\n".join(f"- ✓ {line}" for line in lines)), kind="success")


    N = 256
    X = 2 * np.pi * np.arange(N) / N - np.pi
    SIGNAL = (np.abs(X) < 1).astype(float) + 0.5 * np.cos(3 * X)
    FREQ = np.fft.fftfreq(N, 1 / N)
    NOISE = np.random.default_rng(7).normal(size=N)


    def blur(f, t):
        return np.fft.ifft(np.fft.fft(f) * np.exp(-FREQ**2 * t)).real


    def unblur(f, t, cutoff=None):
        c = np.fft.fft(f) * np.exp(FREQ**2 * t)
        if cutoff is not None:
            c[np.abs(FREQ) > cutoff] = 0
        return np.fft.ifft(c).real


    def rel_error(f):
        return np.linalg.norm(f - SIGNAL) / np.linalg.norm(SIGNAL)
    return (BLUE, Fraction, GREY, INK, N, NOISE, RED, SIGNAL, X, blur, checks, mo, np, plt, rel_error, unblur)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Un-blurring a signal

    Heat blur for time $t$ multiplies frequency $n$ by $e^{-n^2 t}$. Add noise, then divide by the
    same factors, keeping only frequencies up to the cutoff $K$ (128 keeps them all).
    """)
    return


@app.cell
def _(mo):
    log_t = mo.ui.slider(-3.3, -2, step=0.05, value=-2.7, label="log10 of blur time t", show_value=True)
    log_noise = mo.ui.slider(-8, -1, step=0.5, value=-4, label="log10 of noise σ", show_value=True)
    cutoff = mo.ui.slider(1, 128, value=58, label="Cutoff K", show_value=True)
    mo.vstack([log_t, log_noise, cutoff])
    return cutoff, log_noise, log_t


@app.cell
def _(BLUE, GREY, INK, NOISE, SIGNAL, X, blur, checks, cutoff, log_noise, log_t, mo, np, plt, rel_error, unblur):
    _t, _s = 10**log_t.value, 10**log_noise.value
    _meas = blur(SIGNAL, _t) + _s * NOISE
    _errs = np.array([rel_error(unblur(_meas, _t, K)) for K in range(1, 129)])
    _best = int(np.argmin(_errs)) + 1
    _rec = unblur(_meas, _t, cutoff.value)
    _naive = rel_error(unblur(_meas, _t))
    assert _errs.min() <= min(_errs[0], _errs[-1])                 # the best cutoff beats both extremes
    _fig, _ax = plt.subplots(figsize=(10, 3.4), constrained_layout=True)
    _ax.plot(X, SIGNAL, color=INK, lw=2, label="original")
    _ax.plot(X, _meas, color=GREY, lw=1.5, label="blurred + noise")
    _ax.plot(X, np.clip(_rec, -2, 3), color=BLUE, lw=1.5, label=f"inverse up to frequency {cutoff.value}")
    _ax.set(xlim=(-np.pi, np.pi), ylim=(-1, 2.2))
    _ax.legend(frameon=False, fontsize=10, loc="upper left")
    mo.vstack([
        checks(f"Best cutoff for these settings: {_best}, giving {100 * _errs.min():.1f}% error "
               f"(the blurred signal itself is {100 * rel_error(_meas):.1f}% off)."),
        mo.md(f"Exact inverse: off by a factor of **{_naive:.2e}**. Your cutoff {cutoff.value}: "
              f"**{100 * rel_error(_rec):.1f}%** off."),
        _fig,
        mo.callout(mo.md("**Try it.** Keep the noise fixed and lengthen the blur. Does the best cutoff go up or down? "
                         "Why, in terms of where e^(−n²t) falls below the noise?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Sequences that need somewhere to go

    $\tanh(kx)$ on $[-1, 1]$ gets closer and closer to the sign function in the $L^2$ norm. Every
    term is continuous; the limit is not.
    """)
    return


@app.cell
def _(mo):
    k = mo.ui.slider(0, 10, step=1, value=4, label="k = 2 to the power", show_value=True)
    k
    return (k,)


@app.cell
def _(Fraction, checks, k, mo, np):
    _xs = np.linspace(-1, 1, 200_001)
    _dx = _xs[1] - _xs[0]
    _l2 = lambda f: np.sqrt(np.sum(f**2) * _dx)
    _kk = 2**k.value
    _d = _l2(np.tanh(_kk * _xs) - np.sign(_xs))
    _d4 = _l2(np.tanh(4 * _kk * _xs) - np.sign(_xs))
    assert _d4 < 0.55 * _d
    _x = Fraction(1)
    _terms = [_x]
    for _ in range(5):
        _x = _x / 2 + 1 / _x
        _terms.append(_x)
    assert all(q * q != 2 for q in _terms)
    mo.vstack([
        checks(f"‖tanh({_kk}x) − sign(x)‖ = {_d:.4f}, and multiplying k by 4 roughly halves it ({_d4:.4f}).",
               "Newton's rationals for √2 never square to exactly 2."),
        mo.md("Newton's rationals: " + ", ".join(f"{q.numerator}/{q.denominator}" for q in _terms[:5]) + ", …"),
        mo.callout(mo.md("**Try it.** In the maximum norm, the distance between tanh(kx) and sign(x) is always 1 "
                         "(look near x = 0). What does that say about convergence in different norms?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Is this basis orthonormal?

    Coordinates are inner products only for an orthonormal basis. Compare the review's three functions
    on $[0, 1]$ with a genuine orthonormal set.
    """)
    return


@app.cell
def _(mo):
    basis_pick = mo.ui.dropdown(options=["review: 1, sin(10πx), cos(πx)", "orthonormal: 1, √2 sin(2πx), √2 cos(2πx)"],
                                value="review: 1, sin(10πx), cos(πx)", label="Basis")
    basis_pick
    return (basis_pick,)


@app.cell
def _(basis_pick, checks, mo, np):
    _x = (np.arange(400_000) + 0.5) / 400_000
    if basis_pick.value.startswith("review"):
        _B = [np.ones_like(_x), np.sin(10 * np.pi * _x), np.cos(np.pi * _x)]
    else:
        _B = [np.ones_like(_x), np.sqrt(2) * np.sin(2 * np.pi * _x), np.sqrt(2) * np.cos(2 * np.pi * _x)]
    _f = 2 * _B[0] + 17 * _B[1] - _B[2]
    _G = np.array([[np.mean(a * b) for b in _B] for a in _B])
    _c = np.array([np.mean(_f * b) for b in _B])
    assert np.allclose(np.linalg.solve(_G, _c), [2, 17, -1], atol=1e-6)
    _ortho = np.allclose(_G, np.eye(3), atol=1e-6)
    mo.vstack([
        checks("Correcting by the Gram matrix always recovers the true coordinates [2, 17, −1]."),
        mo.md(f"Gram matrix rows: {np.round(_G, 4).tolist()}  \n"
              f"Inner products ⟨f, φₖ⟩: **{np.round(_c, 3).tolist()}** "
              + ("(equal to the coordinates: the basis is orthonormal)." if _ortho else
                 "(not the coordinates [2, 17, −1]: the basis is not orthonormal).")),
        mo.callout(mo.md("**Try it.** Which entries of the review's Gram matrix break orthonormality: the diagonal, "
                         "the off-diagonal, or both?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Convolutions are diagonal in the Fourier basis

    Write an operator on 64 points as a matrix, change to the Fourier basis, and measure how far it is
    from diagonal. Convolutions come out diagonal; other matrices do not.
    """)
    return


@app.cell
def _(mo):
    op_pick = mo.ui.dropdown(options=["blur", "lopsided filter", "discrete Laplacian", "random matrix (not a convolution)"],
                             value="lopsided filter", label="Operator")
    op_pick
    return (op_pick,)


@app.cell
def _(checks, mo, np, op_pick, plt):
    _m = 64
    _ker = np.zeros(_m)
    if op_pick.value == "blur":
        _ker[[0, 1, -1, 2, -2]] = [0.4, 0.25, 0.25, 0.05, 0.05]
    elif op_pick.value == "lopsided filter":
        _ker[[0, 1, 2, -1, -2, 3, -5]] = [0.4, 0.25, 0.05, 0.25, 0.05, 0.3, -0.2]
    else:
        _ker[[0, 1, -1]] = [-2, 1, 1]
    _A = (np.random.default_rng(0).normal(size=(_m, _m)) if op_pick.value.startswith("random")
          else np.array([np.roll(_ker, j) for j in range(_m)]).T)
    _F = np.exp(-2j * np.pi * np.outer(np.arange(_m), np.arange(_m)) / _m) / np.sqrt(_m)
    _D = _F @ _A @ _F.conj().T
    _off = np.max(np.abs(_D - np.diag(np.diag(_D))))
    _is_conv = not op_pick.value.startswith("random")
    if _is_conv:
        assert _off < 1e-12 and np.allclose(np.diag(_D), np.fft.fft(_ker))
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(8, 3.6), constrained_layout=True)
    _a1.imshow(np.abs(_A), cmap="Greys")
    _a2.imshow(np.abs(_D), cmap="Greys")
    _a1.set(xticks=[], yticks=[], title="pixel basis")
    _a2.set(xticks=[], yticks=[], title="Fourier basis")
    mo.vstack([
        checks(f"Largest off-diagonal entry in the Fourier basis: {_off:.1e}; the diagonal is the filter's Fourier "
               "transform.") if _is_conv else
        mo.callout(mo.md(f"Largest off-diagonal entry: **{_off:.2f}**. A random matrix does not commute with shifts, "
                         "so the waves are not its eigenvectors."), kind="warn"),
        _fig,
        mo.callout(mo.md("**Try it.** For the discrete Laplacian, read the diagonal: which frequency is damped most?"),
                   kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Eigenvalues against singular values

    A rotation has complex eigenvalues but both singular values equal 1. The heat operator has
    singular values $e^{-n^2 t}$: all positive, but tending to 0.
    """)
    return


@app.cell
def _(mo):
    angle = mo.ui.slider(0, 180, step=5, value=40, label="Rotation angle (degrees)", show_value=True)
    angle
    return (angle,)


@app.cell
def _(angle, checks, mo, np):
    _th = np.radians(angle.value)
    _R = np.array([[np.cos(_th), -np.sin(_th)], [np.sin(_th), np.cos(_th)]])
    _ev = np.linalg.eigvals(_R)
    _sv = np.linalg.svd(_R, compute_uv=False)
    assert np.allclose(_sv, 1) and np.allclose(np.abs(_ev), 1) and np.isclose(np.linalg.det(_R), 1)
    mo.vstack([
        checks(f"Singular values {np.round(_sv, 6).tolist()}; eigenvalues "
               f"{', '.join(f'{z.real:+.3f}{z.imag:+.3f}i' for z in _ev)}, both of size 1; determinant 1."),
        mo.callout(mo.md("**Try it.** At 180°, are the eigenvalues real? The matrix is −I: a point reflection, which in the plane is a half-turn "
                         "rotation. Is it a mirror reflection? (Check the determinant.)"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Unbounded and bounded operators

    Differentiation stretches $\sin(nx)$ by a factor $n$; heat flow shrinks it by $e^{-n^2 t}$.
    """)
    return


@app.cell
def _(mo):
    freq_n = mo.ui.slider(1, 100, value=10, label="Frequency n", show_value=True)
    freq_n
    return (freq_n,)


@app.cell
def _(checks, freq_n, mo, np):
    _g = 2 * np.pi * np.arange(4096) / 4096
    _s = np.sin(freq_n.value * _g)
    _ds = freq_n.value * np.cos(freq_n.value * _g)
    _ratio = np.sqrt(np.mean(_ds**2) / np.mean(_s**2))
    assert np.isclose(_ratio, freq_n.value)
    mo.vstack([
        checks(f"‖(sin {freq_n.value}x)′‖ / ‖sin {freq_n.value}x‖ = {_ratio:.4f}: the derivative stretches by n, "
               "without limit, so it is unbounded."),
        mo.md(f"Heat flow for t = 0.002 shrinks the same wave by e^(−n²t) = **{np.exp(-freq_n.value**2 * 0.002):.3e}**."),
        mo.callout(mo.md("**Try it.** Unbounded means discontinuous (Proposition 1). Construct two signals that are "
                         "very close in L² but whose derivatives are far apart."), kind="info"),
    ])
    return


@app.cell
def _(mo):
    # Each question: the prompt, four options, the index of the right one, and a note per option.
    # The note on the right option is the full explanation; the others say why that pick is wrong.
    QUIZ = [
        {
            "q": "A microscope blurs images with a known Gaussian (heat-like) blur. Why can't you just apply the exact inverse to sharpen them?",
            "options": [
                "The blur destroys information at every frequency.",
                "The blur's singular values shrink towards 0, so its inverse multiplies some frequencies enormously, and measurement noise there blows up.",
                "The inverse of a convolution is not a convolution.",
                "The exact inverse cannot be computed with the Fourier transform.",
            ],
            "answer": 1,
            "notes": [
                "Heat blur multiplies frequency n by e^(−n²t), small but never zero, so in exact arithmetic nothing is lost.",
                "The inverse multiplies frequency n by e^(n²t), up to 1.7 × 10¹⁴ in the post. A compact operator never has a bounded inverse (Proposition 4), so tiny noise makes huge errors. Keeping only frequencies where the factor is moderate (a truncated SVD) is the standard fix (Engl et al. 1996).",
                "On a grid it is one: dividing by the filter's Fourier coefficients is again a multiplication in the Fourier basis. The trouble is what those huge multipliers do to noise.",
                "It can be: divide each Fourier coefficient by e^(−n²t). The trouble is what that does to noise.",
            ],
        },
        {
            "q": "The singular values of a compact operator tend to 0. Does that mean it has finite rank?",
            "options": [
                "Yes: after some index they are exactly 0.",
                "No: they can approach 0 without ever reaching it, as heat flow's e^(−n²t) do.",
                "Yes, but only on finite-dimensional spaces.",
                "No: compact operators always have infinite rank.",
            ],
            "answer": 1,
            "notes": [
                "This is the review's claim, and it does not follow. Approaching 0 is not reaching 0.",
                "Heat flow is compact and every singular value e^(−n²t) is positive, so its rank is infinite. Finite-rank operators are compact, but so are their limits, which need not have finite rank.",
                "On a finite-dimensional space every operator has finite rank, compact or not; the question is about infinite dimensions.",
                "Finite-rank operators, such as projections onto one vector, are compact too.",
            ],
        },
        {
            "q": "Why is the Fourier basis special for convolutional networks?",
            "options": [
                "It is the only orthonormal basis of L².",
                "Every convolution, whatever its filter, has the Fourier waves as eigenvectors, so in that basis convolving is multiplying frequency by frequency.",
                "It makes networks faster to train on any data.",
                "Neural networks only learn sine waves.",
            ],
            "answer": 1,
            "notes": [
                "There are many orthonormal bases, for example any rotation of one, or the eigenvectors of any compact self-adjoint operator.",
                "Convolutions commute with shifts, and the waves e^(inx) are eigenfunctions of every convolution (Proposition 3). In the Fourier basis a convolution is diagonal; section 4 shows the off-diagonal entries vanish to 10⁻¹².",
                "The speed-up applies to convolutions specifically, through the FFT.",
                "Networks learn all kinds of functions; the waves matter because of what convolution does to them.",
            ],
        },
        {
            "q": "Which of these operators on L² of the circle is NOT bounded?",
            "options": [
                "Heat flow for time t = 0.01.",
                "Averaging each point over a window of width 0.1.",
                "Differentiation d/dx.",
                "Multiplying the signal by cos x.",
            ],
            "answer": 2,
            "notes": [
                "Heat flow multiplies every Fourier coefficient by at most 1, so its norm is 1.",
                "Averaging is a convolution with a box, and its Fourier multipliers have size at most 1.",
                "d/dx sends sin(nx) to n cos(nx), stretching it by n, and n can be as large as you like. By Proposition 1 it is therefore not continuous: tiny fast wiggles in a signal can make large changes in its derivative.",
                "|cos x| ≤ 1, so multiplying by it never increases the norm.",
            ],
        },
        {
            "q": "In Part 4, changing the units of an input changed the gradient. Which result from this post is behind that?",
            "options": [
                "Parseval's identity.",
                "The Riesz representation theorem: the derivative is a functional, and the gradient is the vector that the inner product assigns to it.",
                "The spectral theorem.",
                "Completeness of L².",
            ],
            "answer": 1,
            "notes": [
                "Parseval says coefficients preserve inner products; it does not explain why the gradient depends on one.",
                "A continuous linear functional equals ⟨·, w⟩ for exactly one w, and w depends on the inner product. Change the inner product (for example by changing units) and the same derivative gives a different gradient, as Part 4's Proposition 1 computed.",
                "The spectral theorem diagonalises operators; the gradient question is about functionals.",
                "Completeness guarantees limits exist; it does not single out the gradient.",
            ],
        },
        {
            "q": "The first spectral graph networks multiplied signals by learned weights in the basis of the graph Laplacian's eigenvectors. What was the main practical drawback?",
            "options": [
                "Graph Laplacians have no eigenvectors.",
                "They need the Laplacian's full eigendecomposition, which is expensive for large graphs, and their filters need not be local; polynomial filters of the Laplacian fix both.",
                "They only work on graphs that are circles.",
                "Eigenvectors of graph Laplacians are not orthogonal.",
            ],
            "answer": 1,
            "notes": [
                "A graph Laplacian is a symmetric matrix, so by the spectral theorem it has an orthonormal basis of eigenvectors.",
                "Bruna et al. (2014) used the eigenvectors directly. Defferrard et al. (2016) replaced arbitrary spectral weights by polynomials of the Laplacian, which need no eigendecomposition and act only on nearby nodes: fast and localised. Part 8 builds the graph Laplacian.",
                "On a cycle graph the discrete Fourier waves can be chosen as the eigenvectors, but the method works on any graph.",
                "A symmetric matrix has an orthonormal basis of eigenvectors: Proposition 2 for distinct eigenvalues, and a choice within each eigenspace otherwise.",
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

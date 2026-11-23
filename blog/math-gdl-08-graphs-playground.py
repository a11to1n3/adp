import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium", app_title="Math for GDL, Part 8 · Playground")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Math for GDL, Part 8 · Playground

    This page runs Python in your browser. It is the interactive companion to
    [Graphs a GNN Cannot Tell Apart](../math-gdl-08-graphs.html), which follows §7 of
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
    BLUE, RED, GREY, INK = "#1d4ed8", "#b91c1c", "#6b7280", "#111827"


    def checks(*lines):
        """Green box listing claims whose asserts just passed."""
        return mo.callout(mo.md("\n".join(f"- ✓ {line}" for line in lines)), kind="success")


    def adjacency(n, edges):
        A = np.zeros((n, n))
        for i, j in edges:
            A[i, j] = A[j, i] = 1
        return A


    def cycle(n, start=0):
        return [(start + i, start + (i + 1) % n) for i in range(n)]


    def laplacian(A):
        return np.diag(A.sum(1)) - A


    GRAPHS = {
        "hexagon": (6, cycle(6)),
        "two triangles": (6, cycle(3) + [(3 + i, 3 + (i + 1) % 3) for i in range(3)]),
        "decalin": (10, [(0, 1), (0, 2), (2, 3), (3, 4), (4, 5), (5, 1), (0, 6), (6, 7), (7, 8), (8, 9), (9, 1)]),
        "bicyclopentyl": (10, [(0, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 6), (6, 7), (7, 8), (8, 9), (9, 1), (0, 1)]),
        "cube": (8, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]),
        "Möbius ladder": (8, cycle(8) + [(i, i + 4) for i in range(4)]),
        "path": (4, [(0, 1), (1, 2), (2, 3)]),
        "star": (4, [(0, 1), (0, 2), (0, 3)]),
        "Petersen": (10, cycle(5) + [(5 + i, 5 + (i + 2) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)]),
        "complete K5": (5, [(i, j) for i in range(5) for j in range(i + 1, 5)]),
    }
    return BLUE, GRAPHS, GREY, INK, RED, adjacency, checks, laplacian, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Colour refinement against message passing

    Pick two graphs. Colour refinement (WL) runs on both with shared colours; then 50 random
    message-passing networks compute a feature vector for each graph.
    """)
    return


@app.cell
def _(GRAPHS, mo):
    g1 = mo.ui.dropdown(options=list(GRAPHS), value="hexagon", label="Graph 1")
    g2 = mo.ui.dropdown(options=list(GRAPHS), value="two triangles", label="Graph 2")
    mo.hstack([g1, g2], justify="start", gap=2)
    return g1, g2


@app.cell
def _(GRAPHS, adjacency, checks, g1, g2, laplacian, mo, np):
    _gs = [GRAPHS[g1.value], GRAPHS[g2.value]]
    _As = [adjacency(*g) for g in _gs]
    _col = [[0] * len(A) for A in _As]
    _same = True
    for _ in range(10):
        _table, _new = {}, []
        for A, c in zip(_As, _col):
            _sig = [(c[i], tuple(sorted(c[j] for j in np.nonzero(A[i])[0]))) for i in range(len(A))]
            _new.append([_table.setdefault(s, len(_table)) for s in _sig])
        _col = _new
        _m = max(max(c) for c in _col) + 1
        _same = _same and np.array_equal(np.bincount(_col[0], minlength=_m), np.bincount(_col[1], minlength=_m))


    def _mpnn(A, rng):
        x = np.ones((len(A), 1))
        for _ in range(3):
            W1, W2 = rng.normal(size=(x.shape[1], 8)), rng.normal(size=(x.shape[1], 8))
            x = np.tanh(x @ W1 + A @ x @ W2)
        return x.sum(0)


    _gap = max(np.max(np.abs(_mpnn(_As[0], np.random.default_rng(s)) - _mpnn(_As[1], np.random.default_rng(s))))
               for s in range(50))
    if _same:
        assert _gap < 1e-9                                   # WL-equivalent graphs: identical network outputs
    _spec = [np.round(np.linalg.eigvalsh(laplacian(A)), 3) for A in _As]
    _tri = [int(round(np.trace(A @ A @ A) / 6)) for A in _As]
    mo.vstack([
        checks(("WL gives both graphs the same colour counts in every round, and all 50 networks give identical "
                f"outputs (largest gap {_gap:.0e}).") if _same else
               f"WL tells them apart, and the networks do too (largest output gap {_gap:.2f})."),
        mo.md(f"**{g1.value}**: Laplacian eigenvalues {_spec[0].tolist()}, triangles {_tri[0]}.  \n"
              f"**{g2.value}**: Laplacian eigenvalues {_spec[1].tolist()}, triangles {_tri[1]}."),
        mo.callout(mo.md("**Try it.** Compare the Petersen graph with any other 3-regular graph on 10 nodes you can "
                         "build. Does WL ever help on regular graphs?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · What the Laplacian knows

    For any graph in the list: the Laplacian spectrum, how many pieces it has, and whether it is
    bipartite (the normalised Laplacian reaches 2).
    """)
    return


@app.cell
def _(GRAPHS, mo):
    g3 = mo.ui.dropdown(options=list(GRAPHS), value="cube", label="Graph")
    g3
    return (g3,)


@app.cell
def _(GRAPHS, adjacency, checks, g3, laplacian, mo, np):
    _A = adjacency(*GRAPHS[g3.value])
    _L = laplacian(_A)
    _ev = np.linalg.eigvalsh(_L)
    _x = np.random.default_rng(0).normal(size=len(_A))
    _energy = sum((_x[i] - _x[j]) ** 2 for i, j in GRAPHS[g3.value][1])
    assert np.isclose(_x @ _L @ _x, _energy) and _ev.min() > -1e-12
    _d = 1 / np.sqrt(_A.sum(1))
    _top = np.linalg.eigvalsh(np.eye(len(_A)) - _d[:, None] * _A * _d[None, :]).max()
    _pieces = int(np.sum(np.abs(_ev) < 1e-9))
    mo.vstack([
        checks("xᵀLx equals the sum of squared differences along edges, so L is positive semidefinite.",
               f"Zero eigenvalues: {_pieces}, the number of connected pieces."),
        mo.md(f"Eigenvalues: {np.round(_ev, 3).tolist()}  \nLargest normalised eigenvalue: **{_top:.4f}** "
              + ("(= 2: bipartite)." if np.isclose(_top, 2) else "(< 2: has an odd cycle).")),
        mo.callout(mo.md("**Try it.** Which graphs in the list are bipartite? Check your answer against the largest "
                         "normalised eigenvalue."), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · k-nearest-neighbour graphs

    Two clusters of 40 points. Connect each point to its $k$ nearest neighbours and make the edges
    undirected. Is the graph $k$-regular? Is it connected?
    """)
    return


@app.cell
def _(mo):
    knn_k = mo.ui.slider(1, 12, value=4, label="k", show_value=True)
    gap = mo.ui.slider(0.5, 8, step=0.5, value=6, label="Distance between clusters", show_value=True)
    mo.hstack([knn_k, gap], justify="start", gap=2)
    return gap, knn_k


@app.cell
def _(checks, gap, knn_k, laplacian, mo, np):
    _rng = np.random.default_rng(8)
    _pts = np.r_[_rng.normal(0, 0.3, size=(40, 2)), _rng.normal(0, 0.3, size=(40, 2)) + [gap.value, 0]]
    _d2 = ((_pts[:, None] - _pts[None]) ** 2).sum(-1)
    np.fill_diagonal(_d2, np.inf)
    _A = np.zeros((80, 80))
    for _i in range(80):
        _A[_i, np.argsort(_d2[_i])[:knn_k.value]] = 1
    _A = np.maximum(_A, _A.T)
    _deg = _A.sum(1)
    _pieces = int(np.sum(np.abs(np.linalg.eigvalsh(laplacian(_A))) < 1e-9))
    assert _deg.min() >= knn_k.value
    mo.vstack([
        checks(f"Every node has at least k = {knn_k.value} neighbours."),
        mo.md(f"Degrees range from **{int(_deg.min())}** to **{int(_deg.max())}**; the graph has **{_pieces}** "
              f"connected piece{'s' if _pieces != 1 else ''}."),
        mo.callout(mo.md("**Try it.** For k = 4, how close must the clusters be before the graph connects?"),
                   kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Low-pass filtering on a grid graph

    A smooth signal on a 10 × 10 grid, plus noise. Keep the $K$ lowest graph frequencies.
    """)
    return


@app.cell
def _(mo):
    keep = mo.ui.slider(1, 100, value=10, label="Frequencies kept K", show_value=True)
    noise_level = mo.ui.slider(0, 1, step=0.05, value=0.4, label="Noise", show_value=True)
    mo.hstack([keep, noise_level], justify="start", gap=2)
    return keep, noise_level


@app.cell
def _(checks, keep, laplacian, mo, noise_level, np, plt):
    _s = 10
    _A = np.zeros((100, 100))
    for _r in range(_s):
        for _c in range(_s):
            _i = _r * _s + _c
            if _c + 1 < _s:
                _A[_i, _i + 1] = _A[_i + 1, _i] = 1
            if _r + 1 < _s:
                _A[_i, _i + _s] = _A[_i + _s, _i] = 1
    _lam, _U = np.linalg.eigh(laplacian(_A))
    _rr, _cc = np.divmod(np.arange(100), _s)
    _smooth = np.cos(np.pi * _rr / 9) + 0.5 * np.cos(np.pi * _cc / 9)
    _noisy = _smooth + noise_level.value * np.random.default_rng(9).normal(size=100)
    _f = _U[:, :keep.value] @ (_U[:, :keep.value].T @ _noisy)
    _err = lambda f: np.linalg.norm(f - _smooth) / np.linalg.norm(_smooth)
    assert np.allclose(_U @ (_U.T @ _noisy), _noisy)
    _fig, _axes = plt.subplots(1, 3, figsize=(9, 3), constrained_layout=True)
    for _ax, _img, _t in zip(_axes, [_smooth, _noisy, _f], ["smooth", f"noisy ({100 * _err(_noisy):.0f}% off)",
                                                         f"K = {keep.value} ({100 * _err(_f):.0f}% off)"]):
        _ax.imshow(_img.reshape(_s, _s), cmap="Greys")
        _ax.set(xticks=[], yticks=[], title=_t)
    mo.vstack([
        checks("The graph Fourier transform is invertible: U Uᵀ x = x."),
        _fig,
        mo.callout(mo.md("**Try it.** With no noise, which K gives zero error? Why is the smooth signal not exactly "
                         "captured by a handful of grid eigenvectors?"), kind="info"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Relabelling and the sign of an eigenvector

    Relabel the nodes of the Möbius ladder at random. The spectrum is unchanged and a message-passing
    layer commutes with the relabelling, but the computed eigenvectors need not match the relabelled
    originals: they can come back with flipped signs.
    """)
    return


@app.cell
def _(mo):
    perm_seed = mo.ui.slider(0, 30, value=1, label="Random relabelling", show_value=True)
    perm_seed
    return (perm_seed,)


@app.cell
def _(GRAPHS, adjacency, checks, laplacian, mo, np, perm_seed):
    _A = adjacency(*GRAPHS["Möbius ladder"])
    _rng = np.random.default_rng(perm_seed.value)
    _P = np.eye(8)[_rng.permutation(8)]
    _X = _rng.normal(size=(8, 3))
    _W1, _W2 = _rng.normal(size=(3, 4)), _rng.normal(size=(3, 4))
    _layer = lambda A, X: np.tanh(X @ _W1 + A @ X @ _W2)
    assert np.allclose(_layer(_P @ _A @ _P.T, _P @ _X), _P @ _layer(_A, _X))
    _l1, _U1 = np.linalg.eigh(laplacian(_A))
    _l2, _U2 = np.linalg.eigh(_P @ laplacian(_A) @ _P.T)
    assert np.allclose(_l1, _l2)
    _simple = [k for k in range(8) if all(abs(_l1[k] - _l1[j]) > 1e-9 for j in range(8) if j != k)]
    _signs = [int(np.sign((_P @ _U1[:, k]) @ _U2[:, k])) for k in _simple]
    mo.vstack([
        checks("The relabelled message-passing layer equals the relabelled output.", "The spectrum is unchanged."),
        mo.md(f"For the eigenvalues that do not repeat ({', '.join(f'{_l1[k]:.3f}' for k in _simple)}), the "
              f"recomputed eigenvector equals the relabelled original times **{_signs}**. A −1 is a sign flip: the "
              "positional encoding changed although the graph did not."),
        mo.callout(mo.md("**Try it.** The Möbius ladder has repeated eigenvalues too. For those, compare the 2-D "
                         "eigenspaces instead of single vectors: are they the same plane?"), kind="info"),
    ])
    return


@app.cell
def _(mo):
    # Each question: the prompt, four options, the index of the right one, and a note per option.
    # The note on the right option is the full explanation; the others say why that pick is wrong.
    QUIZ = [
        {
            "q": "With no node features, why does every message-passing network give the hexagon and the two triangles the same output?",
            "options": [
                "The networks are not trained long enough.",
                "Every node in both graphs sees the same thing at every layer: its own feature and two neighbours with the same features, so WL, and with it message passing, cannot tell them apart.",
                "The two graphs are isomorphic.",
                "Sum aggregation loses information that max aggregation keeps.",
            ],
            "answer": 1,
            "notes": [
                "No training helps: the network's inputs are already identical, node by node, at every layer.",
                "Message passing updates a node from its feature and the multiset of its neighbours' features, exactly the information WL colour refinement uses. Both graphs are 2-regular, so every node gets the same colour forever (Theorem 1; Xu et al. 2019, Morris et al. 2019).",
                "They are not: one is connected, the other has two pieces.",
                "Max aggregation sees even less than sum; neither can beat WL here.",
            ],
        },
        {
            "q": "Which of these numbers separates the hexagon from the two triangles?",
            "options": [
                "The number of edges.",
                "The degree of each node.",
                "The number of zero eigenvalues of the graph Laplacian.",
                "The WL colour counts after three rounds.",
            ],
            "answer": 2,
            "notes": [
                "Both have six edges.",
                "Every node has degree 2 in both graphs.",
                "The zero eigenvalues of L count connected pieces (Proposition 2): one for the hexagon, two for the triangles. Counting triangles, trace(A³)/6, also works: 0 against 2.",
                "WL never separates them; its colour counts stay equal in every round.",
            ],
        },
        {
            "q": "Laplacian eigenvectors are used as positional encodings for nodes. What goes wrong if you use them as they are?",
            "options": [
                "They are too expensive to compute for any graph.",
                "Each eigenvector is only defined up to sign, and up to a rotation when an eigenvalue repeats, so relabelling the same graph can change the encodings.",
                "They depend on the node features.",
                "They are always the same for every node.",
            ],
            "answer": 1,
            "notes": [
                "For small and medium graphs they are cheap enough; cost is not the main issue.",
                "If u is an eigenvector, so is −u, and a repeated eigenvalue leaves a whole subspace of choices. Dwivedi et al. (2023) flip signs at random during training; Lim et al. (2023) build sign- and basis-invariant networks (SignNet, BasisNet). Section 5 shows flips happening.",
                "They come from the graph's structure alone.",
                "Only the first eigenvector (for eigenvalue 0) is constant on a connected graph.",
            ],
        },
        {
            "q": "You build a 5-nearest-neighbour graph from a point cloud. What is guaranteed?",
            "options": [
                "Every node has exactly 5 neighbours.",
                "The graph is connected.",
                "Every node has at least 5 neighbours once edges are made undirected.",
                "The graph is bipartite.",
            ],
            "answer": 2,
            "notes": [
                "A point can be the nearest neighbour of many others and gain extra edges when they are made undirected; the post's example has degrees up to 8 with k = 4.",
                "It rules out isolated nodes, but not separate pieces: two far-apart clusters never link, and the post's example has two pieces.",
                "Each node chose 5 neighbours itself, and making edges undirected can only add more. The review's claim that the graph is k-regular does not hold, and while no node is left isolated, the graph can still fall into pieces.",
                "Nearest-neighbour graphs are full of triangles, which are odd cycles.",
            ],
        },
        {
            "q": "On a fine grid, the graph Laplacian L = D − A divided by h² approximates which continuous operator?",
            "options": [
                "The gradient.",
                "The Laplacian Δ.",
                "Minus the Laplacian, −Δ.",
                "The identity.",
            ],
            "answer": 2,
            "notes": [
                "L maps a signal on nodes to a signal on nodes; a gradient would produce one value per edge.",
                "Close, but the sign is wrong: L is positive semidefinite, while Δ has eigenvalues −n² ≤ 0.",
                "On a cycle, L/h² sends sin(3x) to about 9 sin(3x), and −Δ sin(3x) = 9 sin(3x). That is why xᵀLx = Σ(xᵢ − xⱼ)² ≥ 0 is the Dirichlet energy, and why the review's continuous identity needs a minus sign.",
                "L annihilates constants, so it is far from the identity.",
            ],
        },
        {
            "q": "Bidirectional (unmasked) self-attention passes messages over the complete graph of tokens. Without positional encodings, what can it not tell apart?",
            "options": [
                "Sentences with different words.",
                "Sentences of different lengths.",
                "Two orderings of the same words.",
                "Nothing; attention is fully expressive.",
            ],
            "answer": 2,
            "notes": [
                "Different words give different features, which attention sees.",
                "Different lengths give different numbers of nodes, which sum-type readouts can detect.",
                "On the complete graph every token is a neighbour of every other, so relabelling the tokens is a symmetry, and attention is permutation equivariant, by the same argument as Proposition 1. (A causal mask breaks this symmetry.) Reordering the words just reorders the outputs. Positional encodings break this symmetry, just as Laplacian encodings do for graphs.",
                "Without positions, attention cannot see order at all.",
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

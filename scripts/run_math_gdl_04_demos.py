"""Run the Math for GDL Part 4 demos end to end and save the post's figures.

Mirrors blog/math-gdl-04-calculus.ipynb. Run from the repo root:
    python3 scripts/run_math_gdl_04_demos.py
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14})
rng = np.random.default_rng(4)
OUT = "assets/images"
BLUE, RED, GREY, INK = "#1d4ed8", "#b91c1c", "#6b7280", "#111827"


# ------------------------------------------------------------- demo 1: the opening puzzle
# A linear model with two inputs, fitted by gradient descent on the mean squared error.
# Recording input 2 in decimetres, centimetres or millimetres instead of metres multiplies that
# column by 10, 100 or 1000. The best possible fit is the same; only the coordinates change.
n = 200
X = rng.normal(size=(n, 2))
y = X @ np.array([2.0, -1.0]) + 0.1 * rng.normal(size=n)


def run_gd(Xs, precond=None, tol=1e-6, max_steps=2_000_000, keep=False):
    """Gradient descent with the best fixed step size; P^-1 grad if a preconditioner P is given.
    Stops when the predictions are within a relative 1e-6 of the least-squares predictions."""
    H = Xs.T @ Xs / n                                 # Hessian of the loss (1/2n)||Xs w - y||^2
    b = Xs.T @ y / n
    w_star = np.linalg.solve(H, b)
    Pinv = np.eye(2) if precond is None else np.linalg.inv(precond)
    lam = np.linalg.eigvals(Pinv @ H).real
    eta = 2 / (lam.min() + lam.max())                 # optimal fixed step for a quadratic
    w, path, losses = np.zeros(2), [np.zeros(2)], []
    target = np.linalg.norm(Xs @ w_star)
    for t in range(1, max_steps + 1):
        w = w - eta * Pinv @ (H @ w - b)
        if keep:
            path.append(w.copy())
            losses.append(np.mean((Xs @ w - y) ** 2) / 2)
        if np.linalg.norm(Xs @ (w - w_star)) / target < tol:
            return t, lam.max() / lam.min(), np.array(path), np.array(losses)
    return None, lam.max() / lam.min(), np.array(path), np.array(losses)


UNITS = {"metres": 1, "decimetres": 10, "centimetres": 100, "millimetres": 1000}
steps, kappa = {}, {}
for name, s in UNITS.items():
    Xs = X * np.array([1, s])
    steps[name], kappa[name], _, _ = run_gd(Xs, max_steps=200_000)
assert steps["metres"] == 7 and steps["decimetres"] == 571 and steps["centimetres"] == 57_001
assert steps["millimetres"] is None                   # more than 200,000 steps
assert 8000 < kappa["centimetres"] < 8500             # the curvature ratio grows like (scale)^2
# Rescaling each coordinate by its own curvature (a diagonal inner product) undoes the units.
diag_steps = {name: run_gd(X * np.array([1, s]), precond=np.diag(np.diag((X * [1, s]).T @ (X * [1, s]) / n)))[0]
              for name, s in UNITS.items()}
assert set(diag_steps.values()) == {5}
# Using the whole curvature matrix (Newton's method; here also the natural gradient) needs one step.
full_steps = {name: run_gd(X * np.array([1, s]), precond=(X * [1, s]).T @ (X * [1, s]) / n)[0]
              for name, s in UNITS.items()}
assert set(full_steps.values()) == {1}
assert 1.2 < kappa["metres"] < 1.3
# Rescaling coordinates cannot undo correlation: with strongly correlated inputs, per-coordinate
# scaling still leaves gradient descent slow, because the long axis of the loss is diagonal.
Xcor = X.copy()
Xcor[:, 1] = 0.95 * X[:, 0] + 0.05 * X[:, 1]
cor_diag, cor_kappa, _, _ = run_gd(Xcor, precond=np.diag(np.diag(Xcor.T @ Xcor / n)), max_steps=200_000)
assert cor_diag == 12_120 and 0.998 < np.corrcoef(Xcor.T)[0, 1] < 0.9995
print(f"demo 1 OK - steps {steps}; with per-coordinate scaling {diag_steps}; with full curvature {full_steps}; "
      f"correlated inputs with per-coordinate scaling: {cor_diag} steps")

# Fig. 1 (static fallback, same design as the in-page widget): left, the path on the loss surface in
# metre coordinates; right, loss above its minimum against step for each unit.
fig, (axp, axl) = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1, 1.25]})
Hm, bm = X.T @ X / n, X.T @ y / n
wm = np.linalg.solve(Hm, bm)
g1, g2 = np.meshgrid(np.linspace(-0.3, 2.8, 300), np.linspace(-2.6, 0.5, 300))
D = np.stack([g1 - wm[0], g2 - wm[1]], -1)
Z = 0.5 * np.einsum("...i,ij,...j->...", D, Hm, D)
axp.contour(g1, g2, Z, levels=[0.5 * r * r for r in (0.35, 0.8, 1.35, 2, 2.75)], colors=GREY, linewidths=0.8, alpha=0.6)
_, _, pcm, _ = run_gd(X * np.array([1, 100]), keep=True, max_steps=60_000)
pcm = pcm * np.array([1, 100])                       # back to metre coordinates
above, below = pcm[1:][pcm[1:, 1] > wm[1]], pcm[1:][pcm[1:, 1] <= wm[1]]
wedge = np.vstack([[0, 0], above, wm, below[::-1]])
axp.fill(wedge[:, 0], wedge[:, 1], color=RED, alpha=0.12, lw=0)
for rail in (np.vstack([[0, 0], above, wm]), np.vstack([below, wm])):
    axp.plot(rail[:, 0], rail[:, 1], color=RED, lw=1, ls=(0, (3, 3)), alpha=0.8)
axp.plot(pcm[:41, 0], pcm[:41, 1], color=RED, lw=1.6)
for t in (1_000, 10_000):
    axp.plot(*pcm[t], "o", color=RED, ms=6, mec="white")
    axp.annotate(f"step {t:,}", pcm[t], xytext=(4, 8), textcoords="offset points", color=RED, fontsize=12)
_, _, pm, _ = run_gd(X, keep=True)
axp.plot(pm[:, 0], pm[:, 1], color=BLUE, lw=1.8, marker="o", ms=3.5)
axp.plot(0, 0, "o", mfc="white", mec=INK, mew=1.6, ms=8)
axp.annotate("start", (0, 0), xytext=(-6, 9), textcoords="offset points", fontsize=12)
axp.plot(*wm, "o", color=INK, ms=8)
axp.annotate("minimum", wm, xytext=(4, -26), textcoords="offset points", fontsize=12)
axp.text(1.1, -0.42, "metres", color=BLUE, fontsize=12, rotation=-24)
axp.text(0.08, -1.75, "centimetres", color=RED, fontsize=12)
axp.set(xlim=(-0.3, 2.8), ylim=(-2.6, 0.5), xlabel="weight 1", ylabel="weight 2, per metre", aspect="equal")
axp.set_title("Where gradient descent goes", fontsize=14, loc="left")

for name, colour in [("metres", BLUE), ("decimetres", GREY), ("centimetres", RED)]:
    Xs = X * np.array([1, UNITS[name]])
    _, _, _, losses = run_gd(Xs, keep=True, max_steps=60_000)
    floor = np.mean((Xs @ np.linalg.lstsq(Xs, y, rcond=None)[0] - y) ** 2) / 2
    exc = losses - floor + 1e-16
    axl.loglog(np.arange(1, len(exc) + 1), exc, color=colour, lw=2.4)
    axl.annotate(f"{name}\n{steps[name]:,} steps", (len(exc), exc[-1]), xytext=(0, -12), textcoords="offset points",
                 ha="center", va="top", color=colour, fontsize=12)
_, _, _, losses = run_gd(X * np.array([1, 100]), precond=np.diag(np.diag((X * [1, 100]).T @ (X * [1, 100]) / n)), keep=True)
floor = np.mean((X @ np.linalg.lstsq(X, y, rcond=None)[0] - y) ** 2) / 2
exc = losses - floor + 1e-16
axl.loglog(np.arange(1, len(exc) + 1), exc, color=INK, lw=2, ls="--", label="centimetres, rescaled: 5 steps")
axl.legend(frameon=False, fontsize=12, loc="lower left")
axl.set(xlabel="step (log scale)", ylim=(1e-17, 10), xlim=(0.8, 2e5))
axl.set_title("Loss above its minimum, per step", fontsize=14, loc="left")
fig.savefig(f"{OUT}/blog-math-gdl-04-units.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 2: continuity and Lipschitz
xs_ = np.linspace(-1, 1, 20_001)
abs_slopes = np.abs(np.diff(np.abs(xs_)) / np.diff(xs_))
assert abs_slopes.max() <= 1 + 1e-12                  # |x| is 1-Lipschitz ...
assert np.isclose((abs(1e-8) - abs(-1e-8)) / 2e-8, 0) # ... but its left and right slopes at 0 are -1 and 1
t_ = np.logspace(-12, -1, 50)
assert (np.sqrt(t_) / t_).max() > 1e5                 # sqrt is continuous, but its slope near 0 is unbounded
# x^2 sin(1/x) (with value 0 at 0) is differentiable everywhere, but its derivative jumps around near 0.
dfun = lambda x: 2 * x * np.sin(1 / x) - np.cos(1 / x)
near0 = dfun(1 / (np.pi * np.arange(1000, 1010)))
assert near0.max() > 0.99 and near0.min() < -0.99     # f'(x) keeps hitting +1 and -1 as x -> 0, while f'(0) = 0

# A ReLU network is Lipschitz with constant at most the product of its layers' spectral norms.
W1, W2, W3 = rng.normal(size=(16, 4)), rng.normal(size=(16, 16)), rng.normal(size=(1, 16))
net = lambda x: W3 @ np.maximum(W2 @ np.maximum(W1 @ x, 0), 0)
bound = np.prod([np.linalg.norm(W, 2) for W in (W1, W2, W3)])
ratios = []
for _ in range(5000):
    a, b = rng.normal(size=4), rng.normal(size=4)
    ratios.append(abs(net(a) - net(b))[0] / np.linalg.norm(a - b))
assert max(ratios) <= bound
assert round(bound) == 162 and round(max(ratios)) == 20           # valid but loose
print(f"demo 2 OK - |x| is 1-Lipschitz; sqrt is not; ReLU net: largest observed ratio {max(ratios):.1f} "
      f"<= bound {bound:.1f}")

# ------------------------------------------------------------- demo 3: gradients need an inner product
f = lambda w: np.log(1 + np.exp(w[0] - 2 * w[1])) + 0.5 * w[0] ** 2       # a smooth scalar field
grad_f = lambda w: np.array([1 / (1 + np.exp(-(w[0] - 2 * w[1]))) + w[0], -2 / (1 + np.exp(-(w[0] - 2 * w[1])))])
w0 = np.array([0.3, -0.4])
for _ in range(50):                                     # directional derivative = <grad f, d>
    d = rng.normal(size=2)
    dd = (f(w0 + 1e-6 * d) - f(w0 - 1e-6 * d)) / 2e-6
    assert np.isclose(dd, grad_f(w0) @ d, atol=1e-8)
# With the inner product <u, v>_M = u^T M v, the gradient is M^{-1} (vector of partial derivatives).
M = np.array([[1.0, 0.0], [0.0, 9.0]])          # the second coordinate counts 3x as long
g_M = np.linalg.solve(M, grad_f(w0))
for _ in range(50):
    d = rng.normal(size=2)
    assert np.isclose(g_M @ M @ d, grad_f(w0) @ d)
cos_angle = g_M @ grad_f(w0) / (np.linalg.norm(g_M) * np.linalg.norm(grad_f(w0)))
assert 45 < np.degrees(np.arccos(cos_angle)) < 47     # a different inner product: the gradient turns by 46 degrees

# Steepest descent depends on the norm: minimise <g, d> over the unit ball of L2, L-infinity, L1.
g = np.array([0.8, -0.3])
angles = np.linspace(0, 2 * np.pi, 200_001)
circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
steepest = {}
for p in [2, np.inf, 1]:
    ball = circle / (np.abs(circle).max(axis=1, keepdims=True) if p == np.inf else
                     (np.abs(circle) ** p).sum(axis=1, keepdims=True) ** (1 / p))
    steepest[p] = ball[np.argmin(ball @ g)]
assert np.allclose(steepest[2], -g / np.linalg.norm(g), atol=1e-4)
assert np.allclose(steepest[np.inf], -np.sign(g), atol=1e-4)       # sign descent
assert np.allclose(steepest[1], [-1, 0], atol=1e-4)                 # move only the largest coordinate
print(f"demo 3 OK - gradient under M differs by {np.degrees(np.arccos(cos_angle)):.1f} deg; steepest "
      f"directions L2 {np.round(steepest[2], 3)}, Linf {np.round(steepest[np.inf], 3)}, L1 {np.round(steepest[1], 3)}")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
for ax, p, name in zip(axes, [2, np.inf, 1], ["$L_2$", r"$L_\infty$", "$L_1$"]):
    ball = circle / (np.abs(circle).max(axis=1, keepdims=True) if p == np.inf else
                     (np.abs(circle) ** p).sum(axis=1, keepdims=True) ** (1 / p))
    ax.fill(*ball.T, color=BLUE, alpha=0.10)
    ax.plot(*ball.T, color=BLUE, lw=2.2)
    ax.annotate("", xy=g * 1.15, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2))
    ax.text(*(g * 1.15 + [0.06, 0.08]), "gradient", color=GREY, fontsize=12)
    ax.annotate("", xy=steepest[p], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.6))
    ax.set_aspect("equal"); ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45)
    ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_title(f"{name} ball: steepest step")
fig.savefig(f"{OUT}/blog-math-gdl-04-steepest.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 4: finite differences in floating point
fx = np.sin
x0 = 1.0
exact = np.cos(x0)
hs = np.logspace(-15, -1, 141)
err_fwd = np.abs((fx(x0 + hs) - fx(x0)) / hs - exact)
err_ctr = np.abs((fx(x0 + hs) - fx(x0 - hs)) / (2 * hs) - exact)
# Truncation error: slope 1 for forward, slope 2 for central, at large h.
big = hs > 1e-4
slope_fwd = np.polyfit(np.log10(hs[big]), np.log10(err_fwd[big]), 1)[0]
slope_ctr = np.polyfit(np.log10(hs[hs > 1e-2]), np.log10(err_ctr[hs > 1e-2]), 1)[0]
assert abs(slope_fwd - 1) < 0.05 and abs(slope_ctr - 2) < 0.05
# Rounding error takes over for small h: the best h is near 1e-8 (forward) and 1e-5 (central).
h_best_fwd, h_best_ctr = hs[np.argmin(err_fwd)], hs[np.argmin(err_ctr)]
assert 1e-9 <= h_best_fwd <= 1e-7 and 1e-6 <= h_best_ctr <= 1e-4
assert 1e-9 < err_fwd.min() < 5e-9 and err_ctr.min() < 1e-11   # forward: about 2e-9 at best
assert 1e-9 <= h_best_fwd <= 1e-8 and 1e-6 <= h_best_ctr <= 1e-5  # a few times 1e-9 and 1e-6
assert err_fwd[0] > 1e-2 and err_ctr[0] > 1e-2        # at h = 1e-15 both are wrong in the second digit
print(f"demo 4 OK - slopes {slope_fwd:.2f}, {slope_ctr:.2f}; best h {h_best_fwd:.0e} (forward, error "
      f"{err_fwd.min():.0e}), {h_best_ctr:.0e} (central, error {err_ctr.min():.0e})")

fig, ax = plt.subplots(figsize=(11, 4.4), constrained_layout=True)
ax.loglog(hs, err_fwd + 1e-18, color=RED, lw=2.2, label="forward difference")
ax.loglog(hs, err_ctr + 1e-18, color=BLUE, lw=2.4, label="central difference")
ax.set_xlabel("step size h"); ax.set_ylabel("error in the derivative of sin at 1")
ax.set_ylim(1e-13, 1)
ax.legend(frameon=False, fontsize=12, loc="upper center")
ax.text(2e-15, 1e-10, "rounding error\ngrows like 1/h", color=GREY, fontsize=12)
ax.text(1e-3, 1e-11, "truncation error\nshrinks like h or h²", color=GREY, fontsize=12)
fig.savefig(f"{OUT}/blog-math-gdl-04-finite-differences.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 5: the chain rule and backpropagation
A1, b1 = rng.normal(size=(5, 3)), rng.normal(size=5)
A2, b2 = rng.normal(size=(1, 5)), rng.normal(size=1)
x_in, target_y = rng.normal(size=3), 0.7


def forward(A1_):
    h = np.tanh(A1_ @ x_in + b1)
    out = (A2 @ h + b2)[0]
    return 0.5 * (out - target_y) ** 2, h, out


loss0, h, out = forward(A1)
# Backward pass: multiply Jacobians from the loss end, one vector-Jacobian product per layer.
d_out = out - target_y                                # dL/d out
d_h = d_out * A2[0]                                   # times J of the output layer
d_pre = d_h * (1 - h ** 2)                            # times J of tanh (diagonal)
grad_A1 = np.outer(d_pre, x_in)                       # dL/dA1
numeric = np.zeros_like(A1)
for i in range(A1.shape[0]):
    for j in range(A1.shape[1]):
        E = np.zeros_like(A1); E[i, j] = 1e-6
        numeric[i, j] = (forward(A1 + E)[0] - forward(A1 - E)[0]) / 2e-6
assert np.allclose(grad_A1, numeric, atol=1e-8)
# Chain rule as a product of Jacobians: J_{g o f}(x) = J_g(f(x)) J_f(x).
fmap = lambda v: np.array([v[0] * v[1], np.sin(v[0]), v[1] ** 2])
gmap = lambda u: np.array([u[0] + u[2], u[1] * u[2]])
J = lambda F, v, eps=1e-6: np.stack([(F(v + eps * e) - F(v - eps * e)) / (2 * eps) for e in np.eye(len(v))], axis=1)
v0 = np.array([0.4, -1.1])
assert np.allclose(J(lambda v: gmap(fmap(v)), v0), J(gmap, fmap(v0)) @ J(fmap, v0), atol=1e-6)
print(f"demo 5 OK - backprop gradient matches central differences for all {A1.size} weights; chain rule holds")

# ------------------------------------------------------------- demo 6: integrals
fint = lambda x: np.exp(x)
for N in [10, 100, 1000]:
    xs_l = np.linspace(0, 1, N + 1)[:-1]
    left = fint(xs_l).sum() / N
    mid = fint(xs_l + 0.5 / N).sum() / N
    assert abs(N * abs(left - (np.e - 1)) - (np.e - 1) / 2) < 0.05          # error ~ 0.86 / N
    assert abs(N ** 2 * abs(mid - (np.e - 1)) - (np.e - 1) / 24) < 0.005  # error ~ 0.072 / N^2
print("demo 6 OK - left sums converge like 1/N, midpoint sums like 1/N^2, to e - 1 (fundamental theorem)")

# ------------------------------------------------------------- demo 7: divergence and the divergence theorem
# F(x, y) = (x^2, x y) has div F = 2x + x = 3x. On the unit square, both sides of the theorem equal 3/2.
G = 2001
u = np.linspace(0, 1, G)
XX, YY = np.meshgrid(u, u, indexing="ij")
vol = np.trapezoid(np.trapezoid(3 * XX, u, axis=1), u)
flux = (np.trapezoid(np.ones_like(u), u)              # right edge x=1: F.n = x^2 = 1
        + np.trapezoid(u, u)                          # top edge y=1: F.n = x y = x
        - np.trapezoid(0 * u, u) - np.trapezoid(0 * u, u))   # left (x=0) and bottom (y=0) edges: 0
assert np.isclose(vol, 1.5) and np.isclose(flux, 1.5)

# Gradient and divergence are adjoint up to sign when the boundary term vanishes:
# <grad f, F> = -<f, div F> for f = sin(pi x) sin(pi y), which is 0 on the boundary.
fS = np.sin(np.pi * XX) * np.sin(np.pi * YY)
fx_ = np.pi * np.cos(np.pi * XX) * np.sin(np.pi * YY)
fy_ = np.pi * np.sin(np.pi * XX) * np.cos(np.pi * YY)
F1, F2 = XX ** 2 + YY, np.cos(XX * YY)
divF = 2 * XX - XX * np.sin(XX * YY)
I = lambda Z: np.trapezoid(np.trapezoid(Z, u, axis=1), u)
lhs, rhs = I(fx_ * F1 + fy_ * F2), -I(fS * divF)
assert abs(lhs - rhs) < 1e-6 and round(lhs, 4) == -0.3468
# Without the boundary condition the two sides differ by exactly the boundary term.
g_ = 1 + XX                                           # g = 1 + x, not zero on the boundary
lhs2, rhs2 = I(1 * F1 + 0 * F2), -I(g_ * divF)
boundary = (np.trapezoid(2 * (1 + u), u)              # right edge x=1: g F1 = 2 (1 + y)
            - np.trapezoid(1 * u, u)                  # left edge x=0: -g F1 = -(0 + y)
            + np.trapezoid((1 + u) * np.cos(u), u)    # top edge y=1: g F2 = (1 + x) cos(x)
            - np.trapezoid((1 + u) * 1.0, u))         # bottom edge y=0: -g F2 = -(1 + x)
assert abs(lhs2 - rhs2) > 0.5 and abs(lhs2 - (rhs2 + boundary)) < 1e-6 and round(boundary, 4) == 2.2232
print(f"demo 7 OK - divergence theorem: {vol:.4f} = {flux:.4f}; <grad f, F> = {lhs:.4f} = -<f, div F> = {rhs:.4f}; "
      f"without the boundary condition they differ by the boundary term {boundary:.4f}")

# ------------------------------------------------------------- demo 8: the Laplacian
# The Dirichlet energy has a sign: with Delta = div grad, <f, Delta f> = -<grad f, grad f> <= 0.
lapS = -2 * np.pi ** 2 * fS
assert np.isclose(I(fS * lapS), -I(fx_ ** 2 + fy_ ** 2), atol=1e-6)
assert np.isclose(I(fS * lapS), -np.pi ** 2 / 2, atol=1e-6)

# The 5-point stencil is Part 2's rotation-symmetric kernel; divided by h^2 it approximates Delta.
K = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
hh = 1e-3
p0 = np.array([0.3, -0.7])
fl = lambda x, y: np.exp(x) * np.cos(2 * y) + x ** 3 * y
lap_exact = np.exp(p0[0]) * np.cos(2 * p0[1]) - 4 * np.exp(p0[0]) * np.cos(2 * p0[1]) + 6 * p0[0] * p0[1]
stencil = sum(K[i + 1, j + 1] * fl(p0[0] + i * hh, p0[1] + j * hh) for i in (-1, 0, 1) for j in (-1, 0, 1)) / hh ** 2
assert abs(stencil - lap_exact) < 1e-6                 # six decimal places


def lap_numeric(func, p, h=1e-3):
    return sum(K[i + 1, j + 1] * func(p[0] + i * h, p[1] + j * h) for i in (-1, 0, 1) for j in (-1, 0, 1)) / h ** 2


# Theorem: the Laplacian is rotation-invariant: Delta(f o R)(x) = (Delta f)(R x) for every rotation R.
for theta in rng.uniform(0, 2 * np.pi, 5):
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rotated = lambda x, y: fl(*(R @ np.array([x, y])))
    q = rng.normal(size=2)
    assert abs(lap_numeric(rotated, q) - lap_numeric(fl, R @ q)) < 1e-3
# The gradient, by contrast, rotates with the input rather than staying put: grad(f o R)(x) = R^T grad f(Rx).

# Heat flow f <- f + a * (discrete Laplacian of f) smooths an image and lowers its Dirichlet energy.
img = np.zeros((32, 32))
img[8:25, 11:13] = 1; img[8:10, 11:21] = 1; img[15:17, 11:19] = 1   # a blocky F
def lap_grid(Z):
    return sum(K[i + 1, j + 1] * np.roll(Z, (-i, -j), axis=(0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1))
def energy(Z):
    return np.sum((np.roll(Z, -1, 0) - Z) ** 2) + np.sum((np.roll(Z, -1, 1) - Z) ** 2)   # sum of squared differences
# On the grid, too, <f, Lap f> = -energy (summation by parts, with wrap-around boundaries).
assert np.isclose(np.sum(img * lap_grid(img)), -energy(img))
frames, energies = {0: img.copy()}, [energy(img)]
Z = img.copy()
for t in range(1, 201):
    Z = Z + 0.2 * lap_grid(Z)
    energies.append(energy(Z))
    if t in (5, 25, 200):
        frames[t] = Z.copy()
assert all(e2 < e1 for e1, e2 in zip(energies, energies[1:]))       # energy falls at every step
assert np.isclose(Z.sum(), img.sum())                               # heat is conserved
assert round(energies[0], 1) == 66.0 and round(energies[-1], 2) == 0.02
Zbad = img.copy()
for _ in range(300):
    Zbad = Zbad + 0.26 * lap_grid(Zbad)                             # just above 1/4: unstable too
assert np.abs(Zbad).max() > 1e3
Zbad = img.copy()
for _ in range(60):
    Zbad = Zbad + 0.3 * lap_grid(Zbad)                              # step above 1/4: unstable
assert np.abs(Zbad).max() > 1e3
print(f"demo 8 OK - <f, Lap f> = {I(fS * lapS):.4f} = -pi^2/2; stencil error {abs(stencil - lap_exact):.1e}; "
      f"heat flow: energy {energies[0]:.1f} -> {energies[-1]:.2f}, step 0.3 blows up")

fig, axes = plt.subplots(1, 5, figsize=(13, 3.2), constrained_layout=True,
                         gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.6]})
for ax, t in zip(axes[:4], [0, 5, 25, 200]):
    ax.imshow(frames[t], cmap="Greys", vmin=0, vmax=1)
    ax.set_title(f"step {t}"); ax.set_xticks([]); ax.set_yticks([])
axes[4].semilogy(energies, color=BLUE, lw=2.4)
axes[4].set_xlabel("step"); axes[4].set_title("Dirichlet energy")
fig.savefig(f"{OUT}/blog-math-gdl-04-heat.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 9: gradient descent on a quadratic
H2 = np.diag([1.0, 25.0])                             # curvatures 1 and 25, so L = 25 and kappa = 25
w = np.array([1.0, 1.0])
for eta, should_converge in [(1.9 / 25, True), (2.1 / 25, False)]:
    w = np.array([1.0, 1.0])
    for _ in range(500):
        w = w - eta * H2 @ w
    assert (np.linalg.norm(w) < 1e-3) == should_converge   # stable exactly when eta < 2 / L
# With the best fixed step, the error shrinks by (kappa - 1) / (kappa + 1) per step.
eta = 2 / (1 + 25)
w = np.array([1.0, 1.0]); ratios = []
for _ in range(20):
    w_new = w - eta * H2 @ w
    ratios.append(np.linalg.norm(w_new) / np.linalg.norm(w)); w = w_new
assert np.allclose(ratios, 24 / 26)
# The opening numbers follow from this rate: about ln(1e6) / ln((k+1)/(k-1)) ~ (k/2) ln(1e6) steps.
for name in ["metres", "decimetres", "centimetres"]:
    k = kappa[name]
    predicted = np.log(1e6) / np.log((k + 1) / (k - 1))
    assert abs(predicted - steps[name]) / steps[name] < 0.1
assert abs(kappa["centimetres"] / 2 * np.log(1e6) - 57_001) / 57_001 < 0.01
# Millimetres: more than 200,000 steps in the run above, and the formula gives about 5.7 million
# (the in-page widget runs it to the end: 5,700,086).
assert abs(np.log(1e6) / np.log((kappa["millimetres"] + 1) / (kappa["millimetres"] - 1)) - 5.7e6) / 5.7e6 < 0.01
# Natural-gradient steps do not depend on the units: metres and centimetres give the same predictions.
Xc = X * np.array([1, 100])
Hm, Hc = X.T @ X / n, Xc.T @ Xc / n
wm, wc = np.zeros(2), np.zeros(2)
for _ in range(5):
    wm = wm - 0.5 * np.linalg.solve(Hm, Hm @ wm - X.T @ y / n)
    wc = wc - 0.5 * np.linalg.solve(Hc, Hc @ wc - Xc.T @ y / n)
    assert np.allclose(X @ wm, Xc @ wc)
print("demo 9 OK - GD stable iff eta < 2/L; contraction (k-1)/(k+1) per step; natural-gradient path is unit-free")
print("all demos OK")

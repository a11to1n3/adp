"""Run the Math for GDL Part 7 demos end to end and save the post's figures.

Mirrors blog/math-gdl-07-spectral.ipynb. Run from the repo root:
    python3 scripts/run_math_gdl_07_demos.py
"""
from fractions import Fraction

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14})
OUT = "assets/images"
BLUE, RED, GREEN, GREY, INK = "#1d4ed8", "#b91c1c", "#15803d", "#6b7280", "#111827"

# ------------------------------------------------------------- demo 1: the opening puzzle
# A signal on a circle, sampled at N = 256 points: a step plus a slow wave. Heat flow for time t
# multiplies the Fourier coefficient at frequency n by exp(-n^2 t) (Part 4's heat flow, solved
# exactly). Dividing by the same factors undoes it, in exact arithmetic.
N = 256
X = 2 * np.pi * np.arange(N) / N - np.pi
SIGNAL = (np.abs(X) < 1).astype(float) + 0.5 * np.cos(3 * X)
FREQ = np.fft.fftfreq(N, 1 / N)                          # 0, 1, ..., 127, -128, ..., -1
NOISE = np.random.default_rng(7).normal(size=N)          # one fixed noise pattern, scaled below


def blur(f, t):
    return np.fft.ifft(np.fft.fft(f) * np.exp(-FREQ**2 * t)).real


def unblur(f, t, cutoff=None):
    c = np.fft.fft(f) * np.exp(FREQ**2 * t)
    if cutoff is not None:
        c[np.abs(FREQ) > cutoff] = 0                     # keep only frequencies up to the cutoff
    return np.fft.ifft(c).real


def rel_error(f):
    return np.linalg.norm(f - SIGNAL) / np.linalg.norm(SIGNAL)


T, SIGMA = 0.002, 1e-4
blurred = blur(SIGNAL, T)
measured = blurred + SIGMA * NOISE
naive = unblur(measured, T)
cut_errors = np.array([rel_error(unblur(measured, T, K)) for K in range(1, N // 2 + 1)])
BEST_K = int(np.argmin(cut_errors)) + 1
HOOK = {"blurred": rel_error(measured), "naive": rel_error(naive), "best": cut_errors.min(),
        "amplification": np.exp(128**2 * T)}
assert round(HOOK["blurred"], 3) == 0.100 and 8e8 < HOOK["naive"] < 9e8
assert BEST_K == 58 and round(HOOK["best"], 3) == 0.057
assert 1.6e14 < HOOK["amplification"] < 1.8e14
# Without any added noise, rounding error alone (about 1e-16) is amplified the same way.
assert rel_error(unblur(blur(SIGNAL, 0.001), 0.001)) < 1e-8      # mild blur: fine
strong = blur(SIGNAL, 0.005)
assert rel_error(unblur(strong, 0.005)) > 1e15                  # stronger blur: rounding error explodes
print(f"demo 1 OK - blur t = {T}, noise {SIGMA}: blurred error {HOOK['blurred']:.3f}, exact inverse "
      f"{HOOK['naive']:.2e}, cutoff K = {BEST_K} gives {HOOK['best']:.3f}; noiseless t = 0.005 inverse explodes")

# Fig. 1 (static fallback): the three signals and their spectra.
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.25, 1]})
deg = X
a1.plot(deg, SIGNAL, color=INK, lw=2.4, label="original")
a1.plot(deg, measured, color=GREY, lw=1.8, label=f"blurred + noise ({100 * HOOK['blurred']:.0f}% off)")
a1.plot(deg, unblur(measured, T, BEST_K), color=BLUE, lw=1.8, label=f"inverse, frequencies ≤ {BEST_K} ({100 * HOOK['best']:.1f}% off)")
a1.set(xlim=(-np.pi, np.pi), ylim=(-0.9, 2.45), xticks=[-np.pi, 0, np.pi], xticklabels=["−π", "0", "π"], xlabel="position on the circle")
a1.legend(frameon=False, fontsize=11, loc="upper left")
mant, expo = f"{HOOK['naive']:.0e}".split("e+")
a1.text(0, -0.75, rf"exact inverse: off by a factor of ${mant} \times 10^{{{int(expo)}}}$", color=RED, ha="center", fontsize=12)
k = np.arange(N // 2)
coef = lambda f: np.abs(np.fft.fft(f))[: N // 2] / N
a2.semilogy(k, coef(SIGNAL), color=INK, lw=1.6, label="original")
a2.semilogy(k, coef(measured), color=GREY, lw=1.6, label="blurred + noise")
a2.semilogy(k, coef(naive), color=RED, lw=1.2, label="exact inverse")
a2.axvline(BEST_K, color=BLUE, ls="--", lw=1.2)
a2.text(BEST_K + 2, 1e6, f"cutoff {BEST_K}", color=BLUE, fontsize=12)
a2.set(xlim=(0, 128), ylim=(1e-12, 1e12), xlabel="frequency n", ylabel="|Fourier coefficient|")
a2.legend(frameon=False, fontsize=11, loc="lower left")
fig.savefig(f"{OUT}/blog-math-gdl-07-unblur.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 2: completeness
# The rationals are not complete: Newton's method for x^2 = 2 gives rationals that get closer and
# closer together (a Cauchy sequence) but have no rational limit.
x = Fraction(1)
newton = [x]
for _ in range(6):
    x = x / 2 + 1 / x
    newton.append(x)
gaps = [abs(float(newton[i + 1] - newton[i])) for i in range(6)]
assert all(gaps[i + 1] < gaps[i] for i in range(5)) and gaps[-1] < 1e-20
assert all(abs(float(q) - 2**0.5) <= 1.0 for q in newton) and all(          # error squares each step: e_{k+1} <= e_k^2
    abs(float(newton[i + 1]) - 2**0.5) <= abs(float(newton[i]) - 2**0.5) ** 2 + 1e-16 for i in range(5))
assert all(q * q != 2 for q in newton)                   # no rational squares to 2
assert abs(float(newton[-1]) - 2**0.5) < 1e-15
# Continuous functions with the L2 norm are not complete either: tanh(kx) on [-1, 1] is Cauchy in L2,
# but its limit, the sign function, jumps at 0.
xs = np.linspace(-1, 1, 400_001)
dx = xs[1] - xs[0]
l2 = lambda f: np.sqrt(np.sum(f**2) * dx)
ks = [1, 4, 16, 64, 256]
dist_to_sign = [l2(np.tanh(k * xs) - np.sign(xs)) for k in ks]
assert all(dist_to_sign[i + 1] < 0.55 * dist_to_sign[i] for i in range(4))   # shrinks like 1/sqrt(k)
assert l2(np.tanh(256 * xs) - np.tanh(64 * xs)) < 0.1
print("demo 2 OK - Newton's rationals for sqrt(2) are Cauchy with no rational limit; tanh(kx) -> sign(x) in L2: "
      + ", ".join(f"k={k}: {d:.3f}" for k, d in zip(ks, dist_to_sign)))

# Fig. 2: tanh(kx) approaching the sign function.
fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
for k_, col in zip(ks, ["#bfdbfe", "#93c5fd", "#3b82f6", "#1d4ed8", "#1e3a8a"]):
    ax.plot(xs[::200], np.tanh(k_ * xs[::200]), color=col, lw=1.8, label=f"tanh({k_}x)")
ax.plot([-1, 0], [-1, -1], color=RED, lw=2.6)
ax.plot([0, 1], [1, 1], color=RED, lw=2.6, label="limit: sign(x)")
ax.plot([0], [0], "o", color=RED, ms=5)
ax.set(xlim=(-1, 1), ylim=(-1.15, 1.15), xlabel="x")
ax.legend(frameon=False, fontsize=11, loc="upper left", ncol=2)
fig.savefig(f"{OUT}/blog-math-gdl-07-cauchy.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 3: orthonormal bases
# The review's example on [0, 1]: 1, sin(10 pi x), cos(pi x). Its Gram matrix is not the identity, so
# inner products do not return the coefficients 2, 17, -1.
xs01 = (np.arange(1_000_000) + 0.5) / 1_000_000                # midpoint rule on [0, 1]
ip = lambda f, g: np.mean(f * g)
basis = [np.ones_like(xs01), np.sin(10 * np.pi * xs01), np.cos(np.pi * xs01)]
f = 2 * basis[0] + 17 * basis[1] - basis[2]
gram = np.array([[ip(a, b) for b in basis] for a in basis])
naive_coef = np.array([ip(f, b) for b in basis])
assert abs(gram[1, 1] - 0.5) < 1e-9 and abs(gram[2, 2] - 0.5) < 1e-9
assert abs(gram[1, 2] - (1 / (11 * np.pi) + 1 / (9 * np.pi))) < 1e-9   # sin(10 pi x) and cos(pi x) are not orthogonal
assert np.allclose(naive_coef, [2, 8.5 - gram[1, 2], 17 * gram[1, 2] - 0.5], atol=1e-9)
assert np.allclose(np.linalg.solve(gram, naive_coef), [2, 17, -1])      # the Gram matrix repairs it
REVIEW_COEF = naive_coef
# The Fourier basis e^{inx}, n in Z, IS orthonormal for <f, g> = (1/2pi) int f conj(g); on the grid,
# the DFT matrix divided by sqrt(N) is unitary, so coefficients preserve inner products (Parseval).
F = np.exp(-2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N) / np.sqrt(N)
assert np.allclose(F @ F.conj().T, np.eye(N))
u, w = np.random.default_rng(3).normal(size=(2, N))
assert np.isclose(np.vdot(F @ w, F @ u), w @ u)                       # Parseval
# The review's Fourier series uses only n >= 1. That misses the constants: a constant function has
# zero inner product with every e^{inx}, n >= 1, so the series would return 0 for it.
grid = 2 * np.pi * np.arange(4096) / 4096
const = np.ones_like(grid)
assert max(abs(np.mean(const * np.exp(-1j * n_ * grid))) for n_ in range(1, 200)) < 1e-12
print(f"demo 3 OK - review's basis has Gram entries 0.5 and {gram[1, 2]:.4f}; inner products give "
      f"{np.round(REVIEW_COEF, 3)} instead of [2, 17, -1]; DFT is unitary; n >= 1 misses constants")

# ------------------------------------------------------------- demo 4: operators
# A linear operator is continuous exactly when it is bounded. Differentiation is not bounded on L2:
# sin(nx) has norm 1/sqrt(2) whatever n is, but its derivative has norm n/sqrt(2).
ratios = []
for n_ in (1, 10, 100):
    s, ds = np.sin(n_ * grid), n_ * np.cos(n_ * grid)
    ratios.append(np.sqrt(np.mean(ds**2) / np.mean(s**2)))
assert np.allclose(ratios, [1, 10, 100])
# Heat flow is bounded, with norm 1: it never increases the L2 norm.
for _ in range(20):
    v = np.random.default_rng(_).normal(size=N)
    assert np.linalg.norm(blur(v, 0.01)) <= np.linalg.norm(v) + 1e-12
assert np.allclose(blur(np.ones(N), 0.01), 1)                    # constants are untouched, so the norm is exactly 1
# Riesz: every continuous linear functional on a Hilbert space is an inner product with one vector.
# On R^N that vector is just phi applied to the basis vectors.
phi = lambda v: 3 * v[0] - v[5] + 0.5 * v.sum()
rep = np.array([phi(e) for e in np.eye(N)])
assert np.isclose(phi(u), rep @ u)
print("demo 4 OK - d/dx stretches sin(nx) by n (unbounded); heat flow never increases the norm; "
      "a linear functional is an inner product with phi(e_i)")

# ------------------------------------------------------------- demo 5: the spectral theorem
# Symmetric (self-adjoint) matrices have real eigenvalues and orthonormal eigenvectors.
rng = np.random.default_rng(5)
A = rng.normal(size=(50, 50))
S = A + A.T
lam, V = np.linalg.eig(S)
assert np.max(np.abs(lam.imag)) < 1e-10
lam_h, V_h = np.linalg.eigh(S)
assert np.allclose(V_h.T @ V_h, np.eye(50)) and np.allclose(V_h @ np.diag(lam_h) @ V_h.T, S)
# Every convolution on the circle commutes with shifts, and the Fourier basis diagonalises all of them
# at once: F C F* is diagonal, with the filter's Fourier transform on the diagonal.
kernel = np.zeros(N)
kernel[[0, 1, 2, -1, -2]] = [0.4, 0.25, 0.05, 0.25, 0.05]      # a small blur
kernel[[3, -5]] = [0.3, -0.2]                                  # made lopsided, so it is not symmetric
C = np.array([np.roll(kernel, j) for j in range(N)]).T          # circulant matrix: (C f)_i = sum_j kernel[i - j] f_j
D = F @ C @ F.conj().T
off = D - np.diag(np.diag(D))
assert np.max(np.abs(off)) < 1e-12
assert np.allclose(np.diag(D), np.fft.fft(kernel))
shift = np.roll(np.eye(N), 1, axis=0)
assert np.allclose(C @ shift, shift @ C)
# The discrete Laplacian (Part 2's 1D kernel [1, -2, 1] / h^2) is a convolution too. Its eigenvalues
# are -(2 sin(pi k / N) / h)^2, close to -k^2 for small k and growing without bound as the grid refines.
h = 2 * np.pi / N
lap = np.zeros(N)
lap[[0, 1, -1]] = [-2 / h**2, 1 / h**2, 1 / h**2]
eig_lap = np.fft.fft(lap).real
kk = np.arange(N)
assert np.allclose(eig_lap, -(2 * np.sin(np.pi * kk / N) / h) ** 2)
assert abs(eig_lap[3] + 9) < 0.01 and abs(eig_lap[N // 2]) > 0.4 * N**2 / 4
print(f"demo 5 OK - symmetric 50x50: real eigenvalues, orthonormal eigenvectors; a lopsided 256-point "
      f"convolution becomes diagonal in the Fourier basis (largest off-diagonal {np.max(np.abs(off)):.1e}); "
      f"discrete Laplacian eigenvalue at k=3 is {eig_lap[3]:.4f}")

# Fig. 3: a convolution as a matrix, and the same matrix in the Fourier basis.
fig, (b1, b2) = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
m = 48
small = np.zeros(m)
small[[0, 1, 2, -1, -2, 3, -5]] = [0.4, 0.25, 0.05, 0.25, 0.05, 0.3, -0.2]
Cs = np.array([np.roll(small, j) for j in range(m)]).T
Fs = np.exp(-2j * np.pi * np.outer(np.arange(m), np.arange(m)) / m) / np.sqrt(m)
b1.imshow(np.abs(Cs), cmap="Greys", vmin=0, vmax=0.4)
b1.set(xticks=[], yticks=[], title="convolution, pixel basis")
b2.imshow(np.abs(Fs @ Cs @ Fs.conj().T), cmap="Greys", vmin=0, vmax=0.4)
b2.set(xticks=[], yticks=[], title="the same, Fourier basis")
fig.savefig(f"{OUT}/blog-math-gdl-07-diagonal.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------- demo 6: singular values
# A rotation has complex eigenvalues e^{+-i theta} but both singular values equal 1. At theta = pi it is
# -I, a rotation by half a turn (determinant +1), not a reflection.
theta = 0.7
R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
assert np.allclose(sorted(np.linalg.eigvals(R), key=np.imag), [np.exp(-1j * theta), np.exp(1j * theta)])
assert np.allclose(np.linalg.svd(R, compute_uv=False), [1, 1])
Rpi = np.array([[-1.0, 0], [0, -1]])
assert np.isclose(np.linalg.det(Rpi), 1)
# The heat operator is compact: its singular values exp(-n^2 t) shrink to 0. None of them is 0, so its
# rank is not finite (on the grid: full rank N). The review says compact means finite rank; it does not.
sv = np.sort(np.exp(-FREQ**2 * T))[::-1]
assert np.all(sv > 0) and sv[-1] < 1e-14 and np.linalg.matrix_rank(np.diag(np.exp(-FREQ**2 * 0.0005))) == N
# Keeping the k largest singular values gives the best rank-k approximation (Eckart-Young): the error in
# the operator norm is the next singular value.
B = rng.normal(size=(40, 30))
Ub, sb, Vbt = np.linalg.svd(B, full_matrices=False)
for r in (1, 5, 10):
    Br = Ub[:, :r] @ np.diag(sb[:r]) @ Vbt[:r]
    assert np.isclose(np.linalg.norm(B - Br, 2), sb[r])
print("demo 6 OK - rotation: eigenvalues e^(+-i theta), singular values 1; heat operator: singular values "
      "positive but tending to 0 (compact, not finite rank); truncated SVD error = next singular value")

# ------------------------------------------------------------- demo 7: the heat equation and the cutoff
# Fourier's solution of the heat equation agrees with Part 4's step-by-step heat flow.
f0 = SIGNAL.copy()
steps, dt = 2000, T / 2000
f_fd = f0.copy()
for _ in range(steps):
    f_fd = f_fd + dt * (np.roll(f_fd, 1) - 2 * f_fd + np.roll(f_fd, -1)) / h**2
f_exact_discrete = np.fft.ifft(np.fft.fft(f0) * np.exp(eig_lap * T)).real   # exact for the grid Laplacian
assert np.max(np.abs(f_fd - f_exact_discrete)) < 1e-3
assert np.max(np.abs(f_fd - f_exact_discrete)) < 1e-4                    # step-by-step = grid Fourier solution
CONT_GAP = np.max(np.abs(f_fd - blur(f0, T)))                              # against the continuous e^(-n^2 t) solution
assert 0.003 < CONT_GAP < 0.004
# The heat kernel at time t is positive and has total mass 1: heat flow averages, it never sharpens.
kern = np.fft.ifft(np.exp(-FREQ**2 * T)).real
assert kern.min() > -1e-12 and np.isclose(kern.sum(), 1)
# Error against the cutoff is U-shaped: too low loses the signal, too high lets amplified noise in.
CURVES = {}
for s_ in (1e-6, 1e-4, 1e-2):
    meas = blur(SIGNAL, T) + s_ * NOISE
    errs = np.array([rel_error(unblur(meas, T, K)) for K in range(1, N // 2 + 1)])
    CURVES[s_] = errs
    assert errs[0] > errs.min() and errs[-1] > 100 * errs.min()
assert [int(np.argmin(CURVES[s_])) + 1 for s_ in (1e-6, 1e-4, 1e-2)] == [75, 58, 33]
print(f"demo 7 OK - step-by-step heat flow matches the grid Fourier solution, and the continuous one to {CONT_GAP:.4f}; heat kernel is positive with mass 1; "
      "best cutoffs 75, 58, 33 for noise 1e-6, 1e-4, 1e-2")

# Fig. 4: error against cutoff for three noise levels.
fig, ax = plt.subplots(figsize=(9, 4.4), constrained_layout=True)
for (s_, errs), col in zip(CURVES.items(), [GREEN, BLUE, RED]):
    ax.semilogy(np.arange(1, N // 2 + 1), errs, color=col, lw=2, label=f"noise {s_:g}")
    K = int(np.argmin(errs)) + 1
    ax.plot(K, errs.min(), "o", color=col, ms=7)
ax.axhline(HOOK["blurred"], color=GREY, ls="--", lw=1)
ax.text(2, HOOK["blurred"] * 1.25, "error of the blurred signal itself", color=GREY, fontsize=11)
ax.set(xlim=(0, 128), ylim=(0.02, 1e4), xlabel="cutoff frequency K", ylabel="error after un-blurring (relative)")
ax.legend(frameon=False, fontsize=11, loc="upper left")
fig.savefig(f"{OUT}/blog-math-gdl-07-cutoff.png", dpi=150)
plt.close(fig)
print("all demos OK")

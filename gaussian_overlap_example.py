"""
Pointwise illustration of Gaussian-Mixture reduction under the Cauchy-Schwarz
divergence.

We fix a target p (K_p = 5 components) and optimise a predicted q (K_q = 2
components) to minimise

        D_CS(p, q) = -log <p,q> + 1/2 log <p,p> + 1/2 log <q,q>
                   = -log rho,    rho = <p,q> / sqrt(<p,p><q,q>) = cos(theta).

Every inner product is closed form via the 1-D Gaussian product rule
        z_ab = N(mu_a; mu_b, s_a^2 + s_b^2).

The figure shows, for several optimisation steps:
    - target p (grey fill), predicted q (blue),
    - the OVERLAP INTEGRAND p(x)q(x) (orange fill).  Its area is <p,q>,
      i.e. the "shared mass" the cosine rewards -- watch it grow as theta shrinks.
Bottom row: D_CS and the angle theta over the whole run.
"""

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ----------------------------------------------------------------------
# Target p : 5 components (frozen).  Non-trivial widths / weights.
# ----------------------------------------------------------------------
p_w = np.array([0.25, 0.20, 0.15, 0.25, 0.15])
p_m = np.array([-4.2, -1.6, 0.3, 2.4, 4.6])
p_s = np.array([0.55, 0.80, 0.45, 0.65, 0.50])


# ----------------------------------------------------------------------
# Closed-form overlaps for 1-D Gaussian mixtures.
# ----------------------------------------------------------------------
def gauss_overlap(m_a, s_a, m_b, s_b):
    """z_ab = N(m_a; m_b, s_a^2 + s_b^2), broadcast over component grids."""
    var = s_a[:, None] ** 2 + s_b[None, :] ** 2
    return np.exp(-0.5 * (m_a[:, None] - m_b[None, :]) ** 2 / var) / np.sqrt(
        2 * np.pi * var
    )


def inner(wa, ma, sa, wb, mb, sb):
    Z = gauss_overlap(ma, sa, mb, sb)  # (Ka, Kb)
    return wa @ Z @ wb


def cs_divergence(params):
    w, m, s = unpack(params)
    pp = inner(p_w, p_m, p_s, p_w, p_m, p_s)
    pq = inner(p_w, p_m, p_s, w, m, s)
    qq = inner(w, m, s, w, m, s)
    rho = pq / np.sqrt(pp * qq)
    rho = np.clip(rho, 1e-12, 1.0)
    return -np.log(rho), rho


# ----------------------------------------------------------------------
# Parametrisation of q (K_q = 2): free logits -> softmax weights,
# free means, log-sigmas -> positive sigmas.
# ----------------------------------------------------------------------
def unpack(params):
    logit, m, logs = params[:2], params[2:4], params[4:6]
    w = np.exp(logit - logit.max())
    w = w / w.sum()
    return w, m, np.exp(logs)


# Deliberately poor init: both components huddled left, too narrow.
params = np.array([0.0, 0.0, -3.5, -2.5, np.log(0.6), np.log(0.6)])


def loss_only(p):
    return cs_divergence(p)[0]


def num_grad(p, eps=1e-5):
    g = np.zeros_like(p)
    for i in range(len(p)):
        d = np.zeros_like(p)
        d[i] = eps
        g[i] = (loss_only(p + d) - loss_only(p - d)) / (2 * eps)
    return g


# ----------------------------------------------------------------------
# Adam.
# ----------------------------------------------------------------------
lr, b1, b2, eps = 0.08, 0.9, 0.999, 1e-8
mt = np.zeros_like(params)
vt = np.zeros_like(params)
n_steps = 260

history = {"step": [], "cs": [], "theta": [], "params": []}
for t in range(1, n_steps + 1):
    cs, rho = cs_divergence(params)
    history["step"].append(t - 1)
    history["cs"].append(cs)
    history["theta"].append(np.degrees(np.arccos(np.clip(rho, -1, 1))))
    history["params"].append(params.copy())

    g = num_grad(params)
    mt = b1 * mt + (1 - b1) * g
    vt = b2 * vt + (1 - b2) * g * g
    mhat = mt / (1 - b1**t)
    vhat = vt / (1 - b2**t)
    params = params - lr * mhat / (np.sqrt(vhat) + eps)


# ----------------------------------------------------------------------
# Plot.
# ----------------------------------------------------------------------
def pdf(x, w, m, s):
    return (
        w[:, None]
        * np.exp(-0.5 * ((x[None, :] - m[:, None]) / s[:, None]) ** 2)
        / (s[:, None] * np.sqrt(2 * np.pi))
    ).sum(0)


xs = np.linspace(-7, 7, 800)
p_curve = pdf(xs, p_w, p_m, p_s)

snap_steps = [0, 15, 35, 70, 130, 259]  # which recorded steps to show
fig = plt.figure(figsize=(15, 8.5))
gs = fig.add_gridspec(3, len(snap_steps), height_ratios=[3, 3, 3])

for k, st in enumerate(snap_steps):
    idx = history["step"].index(st)
    w, m, s = unpack(history["params"][idx])
    q_curve = pdf(xs, w, m, s)
    overlap = p_curve * q_curve  # integrand of <p,q>

    ax = fig.add_subplot(gs[0 if k < 3 else 1, k % 3] if False else gs[k // 3, k % 3])
    ax.fill_between(xs, p_curve, color="0.75", label="target $p$ (K=5)", zorder=1)
    ax.plot(xs, q_curve, color="#1f77b4", lw=2.2, label="predicted $q$ (K=2)", zorder=3)
    ax.fill_between(
        xs,
        overlap / overlap.max() * p_curve.max() * 0.9,
        color="#ff7f0e",
        alpha=0.45,
        label=r"overlap $p\,q$ (area $=\langle p,q\rangle$)",
        zorder=2,
    )
    ax.set_title(
        f"step {st}   |   $D_{{CS}}={history['cs'][idx]:.3f}$   |   "
        rf"$\theta={history['theta'][idx]:.1f}^\circ$",
        fontsize=10.5,
    )
    ax.set_xlim(-7, 7)
    ax.set_ylim(0, p_curve.max() * 1.15)
    ax.set_yticks([])
    if k == 0:
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)

# convergence curves across the bottom
axc = fig.add_subplot(gs[2, :])
axc.plot(
    history["step"], history["cs"], color="#d62728", lw=2, label=r"$D_{CS}=-\log\rho$"
)
axc.set_xlabel("optimisation step")
axc.set_ylabel(r"$D_{CS}$", color="#d62728")
axc.tick_params(axis="y", labelcolor="#d62728")
axt = axc.twinx()
axt.plot(
    history["step"],
    history["theta"],
    color="#2ca02c",
    lw=2,
    ls="--",
    label=r"angle $\theta=\arccos\rho$",
)
axt.set_ylabel(r"$\theta$  (degrees)", color="#2ca02c")
axt.tick_params(axis="y", labelcolor="#2ca02c")
for st in snap_steps:
    axc.axvline(st, color="0.6", lw=0.8, ls=":")
axc.set_title(
    "Both fall together: shrinking angle = growing overlap = less information lost",
    fontsize=11,
)
l1, lab1 = axc.get_legend_handles_labels()
l2, lab2 = axt.get_legend_handles_labels()
axc.legend(l1 + l2, lab1 + lab2, loc="upper right", fontsize=9)

fig.suptitle(
    "GMM reduction $p\\,(K{=}5)\\to q\\,(K{=}2)$ under Cauchy--Schwarz divergence: "
    "pointwise view",
    fontsize=13,
    y=0.995,
)
fig.tight_layout(rect=[0, 0, 1, 0.98])
fig.savefig("/home/claude/cs_overlap_demo.png", dpi=130, bbox_inches="tight")
print(
    "saved. final: D_CS = %.4f, theta = %.2f deg, rho = %.4f"
    % (history["cs"][-1], history["theta"][-1], np.exp(-history["cs"][-1]))
)

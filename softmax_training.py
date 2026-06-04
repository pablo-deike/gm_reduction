import matplotlib.pyplot as plt
import torch

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.divergences import cs_divergence, jr2_divergence, l2_divergence

K_TARGET = 2
K_PRED = 5
N_STEPS_PER_ROUND = 500  # steps between each pruning event
LR = 1e-3
N_PRUNE = K_PRED - K_TARGET  # number of components to prune away

target_gm = GaussianMixture.random(n_components=K_TARGET, dim=2, seed=0)

loss_functions = [l2_divergence, jr2_divergence, cs_divergence]
fig, axes = plt.subplots(1, len(loss_functions), figsize=(15, 5))

for ax, loss_fn in zip(axes, loss_functions):
    prediction_gm = GaussianMixture.random(n_components=K_PRED, dim=2)
    logits = torch.zeros(K_PRED, requires_grad=True)
    active = torch.ones(K_PRED, dtype=torch.bool)

    optimizer = torch.optim.Adam([logits, prediction_gm.means, prediction_gm.chol_factor], lr=LR)

    weight_history = []

    print(f"\nTraining with {loss_fn.__name__}")

    for round_idx in range(N_PRUNE + 1):
        for _ in range(N_STEPS_PER_ROUND):
            optimizer.zero_grad()

            # Inactive components get a large negative offset so their softmax weight ≈ 0.
            # Gradient only flows through logits (the offset is a constant).
            logit_offset = (~active).float() * (-1e9)
            prediction_gm.weights = torch.softmax(logits + logit_offset, dim=0)

            loss = loss_fn(prediction_gm, target_gm)
            loss.backward()
            optimizer.step()

            weight_history.append(prediction_gm.weights.detach().clone())

        if round_idx < N_PRUNE:
            with torch.no_grad():
                w = torch.softmax(logits + (~active).float() * (-1e9), dim=0)
                w[~active] = float("inf")  # exclude already-pruned components
                prune_idx = int(w.argmin().item())
                active[prune_idx] = False
            print(
                f"  Round {round_idx + 1}: pruned component {prune_idx} (weight={w[prune_idx]:.4f})"
            )

    print(f"  Final weights: {prediction_gm.weights.detach().round(decimals=4)}")
    print(f"  Final l2:      {l2_divergence(prediction_gm, target_gm).item():.6f}")

    weight_history = torch.stack(weight_history).numpy()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for k in range(K_PRED):
        ax.plot(weight_history[:, k], color=colors[k % len(colors)], label=f"w{k}")

    for i in range(1, N_PRUNE + 1):
        ax.axvline(i * N_STEPS_PER_ROUND, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(loss_fn.__name__)
    ax.set_xlabel("step")
    ax.set_ylabel("weight")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig("weight_history_softmax.png", dpi=150)
plt.show()

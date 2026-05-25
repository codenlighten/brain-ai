#!/usr/bin/env python3
"""Plot the R-STDP navigation experiment.

Reads rstdp_train.csv and rstdp_weights.csv from cwd, writes brain_rstdp.png
with four panels:
  1. Reward (smoothed) over training episodes — the learning curve.
  2. Per-state optimal-action rate over training (rolling avg) — when did each
     state's correct action consolidate?
  3. Final input→readout weight matrix as a heatmap.
  4. Final learned policy diagram.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch


N_INPUTS = 8
N_READS = 4
N_STATES = 4
TARGET = 2
OPTIMAL = {0: 2, 1: 1, 2: 0, 3: 3}   # state -> winner readout
ACTION_MAP = {0: 0, 1: 1, 2: 2, 3: -1}
ACTION_LABEL = {0: "stay", 1: "+1", 2: "+2", -1: "−1"}


def main():
    train_path = Path("rstdp_train.csv")
    weights_path = Path("rstdp_weights.csv")
    for p in (train_path, weights_path):
        if not p.exists():
            print(f"missing {p}; run the experiment first", file=sys.stderr)
            sys.exit(1)

    eps, states, winners, actions, next_states, rewards, reached, optimal = [], [], [], [], [], [], [], []
    with open(train_path) as f:
        for row in csv.DictReader(f):
            eps.append(int(row["episode"]))
            states.append(int(row["state"]))
            winners.append(int(row["winner"]))
            actions.append(int(row["action"]))
            next_states.append(int(row["next_state"]))
            rewards.append(float(row["reward"]))
            reached.append(int(row["reached_target"]))
            optimal.append(int(row["optimal"]))

    W = np.zeros((N_READS, N_INPUTS))
    with open(weights_path) as f:
        for row in csv.DictReader(f):
            pre, post = int(row["pre"]), int(row["post"])
            if pre < N_INPUTS and post >= N_INPUTS:
                W[post - N_INPUTS, pre] = float(row["w"])

    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1.2, 1])
    ax_curve = fig.add_subplot(gs[0, 0])
    ax_perstate = fig.add_subplot(gs[1, 0])
    ax_w = fig.add_subplot(gs[0, 1])
    ax_policy = fig.add_subplot(gs[1, 1])

    # --- (1) Learning curve: rolling reward & target-hit rate ---
    win = 40
    rolling_reach = np.convolve(reached, np.ones(win) / win, mode="valid")
    ax_curve.plot(np.arange(len(rolling_reach)) + win // 2, rolling_reach * 100,
                  color="tab:green", lw=2, label=f"target-hit rate ({win}-ep rolling)")
    ax_curve.axhline(25, color="tab:gray", lw=1, linestyle=":", label="random policy (≈25%)")
    ax_curve.axhline(100, color="tab:gray", lw=1, linestyle=":", label="optimal (100%)")
    ax_curve.set_xlabel("training episode")
    ax_curve.set_ylabel("% episodes reaching target")
    ax_curve.set_title("R-STDP learning curve")
    ax_curve.set_ylim(0, 110)
    ax_curve.legend(loc="lower right", fontsize=9)
    ax_curve.grid(True, alpha=0.3)

    # --- (2) Per-state optimal-action rate over time ---
    per_state_optimal = defaultdict(list)  # state -> list of (ep, was_optimal_choice)
    for ep, st, opt in zip(eps, states, optimal):
        per_state_optimal[st].append((ep, opt))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for st in range(N_STATES):
        seq = per_state_optimal.get(st, [])
        if not seq:
            continue
        xs = [e for e, _ in seq]
        ys = [o for _, o in seq]
        # Adapt window to data length so sparsely-visited states (like P3 once the
        # agent learns to stay in target) still get a visible trace.
        win2 = max(3, min(20, len(ys) // 3))
        rolling = np.convolve(ys, np.ones(win2) / win2, mode="valid")
        ax_perstate.plot(xs[win2 // 2: win2 // 2 + len(rolling)], rolling * 100,
                         color=colors[st], lw=1.8, marker="o", markersize=3,
                         label=f"P{st} → R{OPTIMAL[st]} (n={len(ys)} visits)")
    ax_perstate.set_xlabel("training episode")
    ax_perstate.set_ylabel("% time optimal readout won")
    ax_perstate.set_title(f"Per-state policy consolidation ({win2}-ep rolling)")
    ax_perstate.set_ylim(-5, 110)
    ax_perstate.legend(loc="lower right", fontsize=9)
    ax_perstate.grid(True, alpha=0.3)

    # --- (3) Final weight matrix ---
    im = ax_w.imshow(W, cmap="viridis", aspect="auto", vmin=0)
    ax_w.set_xticks(range(N_INPUTS))
    ax_w.set_yticks(range(N_READS))
    ax_w.set_yticklabels([f"R{r}" for r in range(N_READS)])
    ax_w.set_xlabel("input neuron")
    ax_w.set_title("Final input→readout weights")
    fig.colorbar(im, ax=ax_w, fraction=0.046, pad=0.04)
    for r in range(N_READS):
        for i in range(N_INPUTS):
            color = "white" if W[r, i] < W.max() * 0.5 else "black"
            ax_w.text(i, r, f"{W[r,i]:.2f}", ha="center", va="center",
                      color=color, fontsize=7)

    # --- (4) Policy diagram: states arranged in a ring, learned arrows ---
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, N_STATES, endpoint=False)
    pos = {s: (np.cos(a), np.sin(a)) for s, a in zip(range(N_STATES), angles)}

    # Draw state circles
    for s in range(N_STATES):
        x, y = pos[s]
        face = "gold" if s == TARGET else "lightblue"
        ax_policy.add_patch(plt.Circle((x, y), 0.18, facecolor=face,
                                        edgecolor="black", linewidth=1.5, zorder=2))
        ax_policy.text(x, y, f"P{s}", ha="center", va="center", fontsize=14,
                       fontweight="bold", zorder=3)

    # Most-common winner across the last half of training (long enough that all
    # 4 states show up at least a few times via periodic exploration).
    halfway = len(eps) // 2
    late_per_state = defaultdict(list)
    for i in range(halfway, len(eps)):
        if winners[i] >= 0:
            late_per_state[states[i]].append(winners[i])
    for s in range(N_STATES):
        winners_here = late_per_state.get(s, [])
        if not winners_here:
            continue
        winner = max(set(winners_here), key=winners_here.count)
        action = ACTION_MAP[winner]
        next_s = (s + action) % N_STATES
        x1, y1 = pos[s]
        x2, y2 = pos[next_s]
        is_optimal = (winner == OPTIMAL[s])
        color = "tab:green" if is_optimal else "tab:red"
        if s == next_s:
            # Self-loop
            ax_policy.add_patch(plt.Circle((x1, y1 + 0.30), 0.12, fill=False,
                                            edgecolor=color, linewidth=2.5, zorder=1))
        else:
            arrow = FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=18,
                                     color=color, linewidth=2.5,
                                     connectionstyle="arc3,rad=0.25", zorder=1)
            ax_policy.add_patch(arrow)
        # Action label near midpoint
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax_policy.text(mx * 1.15, my * 1.15, f"R{winner}\n({ACTION_LABEL[action]})",
                       ha="center", va="center", fontsize=9, color=color,
                       fontweight="bold")

    ax_policy.set_xlim(-1.8, 1.8)
    ax_policy.set_ylim(-1.8, 1.8)
    ax_policy.set_aspect("equal")
    ax_policy.axis("off")
    ax_policy.set_title(f"Learned policy (gold = target P{TARGET})")

    fig.tight_layout()
    out = Path("brain_rstdp.png")
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

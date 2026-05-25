#!/usr/bin/env python3
"""Plot the multi-goal navigation experiment.

Reads multigoal_train.csv, multigoal_test.csv, and multigoal_weights.csv from cwd,
writes brain_multigoal.png with three panels:
  1. Learning curve — rolling reward rate over training.
  2. (state, goal) policy grid — colored by correctness, showing winning readout.
  3. Per-readout receptive fields — heatmap of which inputs each readout listens to.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


N_STATE_IN = 8
N_GOAL_IN = 4
N_INPUTS = N_STATE_IN + N_GOAL_IN
N_READS = 16
N_STATES = 4
N_GOALS = 4
ACTION_LABEL = {0: "stay", 1: "+1", 2: "+2", -1: "−1"}


def main():
    train_path = Path("multigoal_train.csv")
    test_path = Path("multigoal_test.csv")
    weights_path = Path("multigoal_weights.csv")
    for p in (train_path, test_path, weights_path):
        if not p.exists():
            print(f"missing {p}; run the experiment first", file=sys.stderr)
            sys.exit(1)

    # --- Load training trajectory ---
    eps, reached_flags = [], []
    with open(train_path) as f:
        for row in csv.DictReader(f):
            eps.append(int(row["episode"]))
            reached_flags.append(int(row["reached"]))

    # --- Load test grid ---
    grid_winner = np.full((N_STATES, N_GOALS), -1, dtype=int)
    grid_correct = np.zeros((N_STATES, N_GOALS), dtype=int)
    grid_action = np.full((N_STATES, N_GOALS), 9, dtype=int)
    grid_optimal = np.zeros((N_STATES, N_GOALS), dtype=int)
    with open(test_path) as f:
        for row in csv.DictReader(f):
            s, g = int(row["state"]), int(row["goal"])
            grid_winner[s, g] = int(row["winner"])
            grid_correct[s, g] = int(row["correct"])
            grid_action[s, g] = int(row["chosen_action"])
            grid_optimal[s, g] = int(row["optimal_action"])

    # --- Load weights ---
    W = np.zeros((N_READS, N_INPUTS))
    with open(weights_path) as f:
        for row in csv.DictReader(f):
            pre, post = int(row["pre"]), int(row["post"])
            if pre < N_INPUTS and post >= N_INPUTS:
                W[post - N_INPUTS, pre] = float(row["w"])

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2], width_ratios=[1, 1])
    ax_curve = fig.add_subplot(gs[0, 0])
    ax_grid = fig.add_subplot(gs[0, 1])
    ax_w = fig.add_subplot(gs[1, :])

    # --- Learning curve ---
    win = 100
    rolling = np.convolve(reached_flags, np.ones(win) / win, mode="valid")
    ax_curve.plot(np.arange(len(rolling)) + win // 2, rolling * 100,
                  color="tab:green", lw=2, label=f"target-hit rate ({win}-ep rolling)")
    ax_curve.axhline(25, color="tab:gray", lw=1, linestyle=":", label="random (≈25%)")
    ax_curve.axhline(100, color="tab:gray", lw=1, linestyle=":", label="perfect (100%)")
    ax_curve.set_xlabel("training episode")
    ax_curve.set_ylabel("% episodes reaching goal")
    ax_curve.set_title("Multi-goal R-STDP learning curve")
    ax_curve.set_ylim(0, 110)
    ax_curve.legend(loc="lower right", fontsize=9)
    ax_curve.grid(True, alpha=0.3)

    # --- (state, goal) grid ---
    grid_color = np.zeros((N_STATES, N_GOALS))
    for s in range(N_STATES):
        for g in range(N_GOALS):
            if grid_correct[s, g] == 1:
                grid_color[s, g] = 1.0
            elif grid_winner[s, g] >= 0:
                grid_color[s, g] = 0.4   # fired but wrong action
            else:
                grid_color[s, g] = 0.0   # silent
    im = ax_grid.imshow(grid_color, cmap="RdYlGn", vmin=0, vmax=1, aspect="equal")
    ax_grid.set_xticks(range(N_GOALS))
    ax_grid.set_xticklabels([f"G={g}" for g in range(N_GOALS)])
    ax_grid.set_yticks(range(N_STATES))
    ax_grid.set_yticklabels([f"S={s}" for s in range(N_STATES)])
    ax_grid.set_xlabel("goal")
    ax_grid.set_ylabel("state")
    n_correct = int(grid_correct.sum())
    ax_grid.set_title(f"Learned (state, goal) → action policy: "
                      f"{n_correct}/16 correct")
    for s in range(N_STATES):
        for g in range(N_GOALS):
            w = grid_winner[s, g]
            if w >= 0:
                act = grid_action[s, g]
                label = f"R{w}\n{ACTION_LABEL[act]}"
            else:
                label = "(silent)"
            opt = grid_optimal[s, g]
            label += f"\n[opt: {ACTION_LABEL[opt]}]"
            ax_grid.text(g, s, label, ha="center", va="center", fontsize=8,
                         fontweight="bold", color="black")

    # --- Per-readout receptive fields ---
    im2 = ax_w.imshow(W, cmap="viridis", aspect="auto", vmin=0)
    ax_w.set_yticks(range(N_READS))
    ax_w.set_yticklabels([f"R{r}" for r in range(N_READS)])
    state_labels = [f"S{i//2}.{i%2}" for i in range(N_STATE_IN)]
    goal_labels = [f"G{i}" for i in range(N_GOAL_IN)]
    ax_w.set_xticks(range(N_INPUTS))
    ax_w.set_xticklabels(state_labels + goal_labels, rotation=0, fontsize=8)
    ax_w.axvline(N_STATE_IN - 0.5, color="white", lw=2)
    ax_w.set_xlabel("inputs (state half | goal half)")
    ax_w.set_title("Per-readout receptive fields — which inputs each readout listens to")
    fig.colorbar(im2, ax=ax_w, fraction=0.025, pad=0.02)

    fig.tight_layout()
    out = Path("brain_multigoal.png")
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

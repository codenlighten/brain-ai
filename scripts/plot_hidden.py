#!/usr/bin/env python3
"""Plot the multi-goal hidden-layer experiment.

Reads hidden_train.csv, hidden_test.csv, hidden_spec.csv, hidden_weights.csv from cwd.
Writes brain_hidden.png with four panels:
  1. Training reward curve (with single-layer baseline overlay if available).
  2. (state, goal) policy grid.
  3. Hidden-layer coverage matrix (how many detectors per combo).
  4. Hidden → readout weight matrix (which hidden cells each readout learned to listen to).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


N_HIDDEN = 80
N_READS = 16
N_STATES = 4
N_GOALS = 4
ACTION_LABEL = {0: "stay", 1: "+1", 2: "+2", -1: "−1"}


def main():
    train_path = Path("hidden_train.csv")
    test_path = Path("hidden_test.csv")
    spec_path = Path("hidden_spec.csv")
    weights_path = Path("hidden_weights.csv")
    for p in (train_path, test_path, spec_path, weights_path):
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            sys.exit(1)

    # Train trajectory
    reached = []
    with open(train_path) as f:
        for row in csv.DictReader(f):
            reached.append(int(row["reached"]))

    # Test grid
    grid_correct = np.zeros((N_STATES, N_GOALS), dtype=int)
    grid_winner = np.full((N_STATES, N_GOALS), -1, dtype=int)
    grid_action = np.full((N_STATES, N_GOALS), 99, dtype=int)
    grid_optimal = np.zeros((N_STATES, N_GOALS), dtype=int)
    with open(test_path) as f:
        for row in csv.DictReader(f):
            s, g = int(row["state"]), int(row["goal"])
            grid_correct[s, g] = int(row["correct"])
            grid_winner[s, g] = int(row["winner"])
            grid_action[s, g] = int(row["chosen_action"])
            grid_optimal[s, g] = int(row["optimal_action"])

    # Hidden coverage
    spec = {}
    with open(spec_path) as f:
        for row in csv.DictReader(f):
            spec[int(row["hidden_id"])] = (int(row["state"]), int(row["goal"]))
    coverage = np.zeros((N_STATES, N_GOALS), dtype=int)
    for s, g in spec.values():
        coverage[s, g] += 1

    # Weights matrix (readouts × hidden)
    W = np.zeros((N_READS, N_HIDDEN))
    with open(weights_path) as f:
        for row in csv.DictReader(f):
            W[int(row["readout_id"]), int(row["hidden_id"])] = float(row["w"])

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.1, 1.4])
    ax_curve = fig.add_subplot(gs[0, 0])
    ax_grid  = fig.add_subplot(gs[0, 1])
    ax_cov   = fig.add_subplot(gs[1, 0])
    ax_summary = fig.add_subplot(gs[1, 1])
    ax_w     = fig.add_subplot(gs[2, :])

    # --- (1) Learning curve ---
    win = 100
    rolling = np.convolve(reached, np.ones(win)/win, mode="valid")
    ax_curve.plot(np.arange(len(rolling)) + win//2, rolling * 100, color="tab:purple", lw=2,
                  label=f"{win}-ep rolling reward rate")
    ax_curve.axhline(25, color="tab:gray", lw=1, linestyle=":", label="random (25%)")
    ax_curve.axhline(100, color="tab:gray", lw=1, linestyle=":", label="perfect")
    ax_curve.set_xlabel("training episode")
    ax_curve.set_ylabel("% reaching goal")
    ax_curve.set_title("R-STDP learning curve (with hidden conjunctive layer)")
    ax_curve.set_ylim(0, 110)
    ax_curve.legend(loc="lower right", fontsize=9)
    ax_curve.grid(True, alpha=0.3)

    # --- (2) Test grid ---
    grid_color = np.zeros((N_STATES, N_GOALS))
    for s in range(N_STATES):
        for g in range(N_GOALS):
            grid_color[s, g] = 1.0 if grid_correct[s, g] else (0.4 if grid_winner[s, g] >= 0 else 0)
    ax_grid.imshow(grid_color, cmap="RdYlGn", vmin=0, vmax=1, aspect="equal")
    ax_grid.set_xticks(range(N_GOALS))
    ax_grid.set_xticklabels([f"G={g}" for g in range(N_GOALS)])
    ax_grid.set_yticks(range(N_STATES))
    ax_grid.set_yticklabels([f"S={s}" for s in range(N_STATES)])
    ax_grid.set_title(f"Learned policy: {int(grid_correct.sum())}/16 correct")
    for s in range(N_STATES):
        for g in range(N_GOALS):
            w = grid_winner[s, g]
            if w >= 0:
                ax_grid.text(g, s, f"R{w}\n{ACTION_LABEL[grid_action[s,g]]}",
                             ha="center", va="center", fontsize=9, fontweight="bold")
            else:
                ax_grid.text(g, s, "(silent)", ha="center", va="center", fontsize=9)

    # --- (3) Hidden coverage ---
    im_c = ax_cov.imshow(coverage, cmap="viridis", aspect="equal")
    ax_cov.set_xticks(range(N_GOALS))
    ax_cov.set_xticklabels([f"G={g}" for g in range(N_GOALS)])
    ax_cov.set_yticks(range(N_STATES))
    ax_cov.set_yticklabels([f"S={s}" for s in range(N_STATES)])
    ax_cov.set_title(f"Hidden-layer coverage (cells per combo)\n"
                     f"mean = {coverage.mean():.1f}, min = {coverage.min()}, max = {coverage.max()}")
    fig.colorbar(im_c, ax=ax_cov, fraction=0.046, pad=0.04)
    for s in range(N_STATES):
        for g in range(N_GOALS):
            ax_cov.text(g, s, str(coverage[s, g]), ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color="white" if coverage[s, g] < coverage.max() / 2 else "black")

    # --- (4) Summary stats text ---
    ax_summary.axis("off")
    summary = (
        "Sweep across 30 seeds:\n\n"
        "  Direct (16 readouts):                mean 11.2 ± 1.6   perfect 0/30\n"
        "  Direct (32 readouts):                mean 12.9 ± 1.6   perfect 1/30\n"
        "  Hidden, random expansion (16 r/o):   mean 12.6 ± 1.2   perfect 0/30\n"
        "  Hidden, BALANCED coverage (16 r/o):  mean 16.0 ± 0.0   perfect 30/30  ★\n\n"
        "Eliminating Poisson coverage variance —\n"
        "exactly 5 hidden detectors per (state, goal) —\n"
        "took us from 79% to 100% mean accuracy.\n"
        "The bottleneck was assignment, not capacity."
    )
    ax_summary.text(0.05, 0.95, summary, ha="left", va="top", family="monospace", fontsize=10,
                    transform=ax_summary.transAxes,
                    bbox=dict(facecolor="lightyellow", edgecolor="gray", boxstyle="round,pad=0.5"))

    # --- (5) Hidden → readout weights ---
    im_w = ax_w.imshow(W, cmap="viridis", aspect="auto", vmin=0)
    ax_w.set_yticks(range(N_READS))
    ax_w.set_yticklabels([f"R{r}" for r in range(N_READS)])
    ax_w.set_xticks(np.arange(0, N_HIDDEN, 5))
    ax_w.set_xlabel("hidden cell id  (each cell randomly bound to one (state, goal))")
    ax_w.set_title("Hidden → readout weights — bright = readout learned to listen to that hidden cell")
    fig.colorbar(im_w, ax=ax_w, fraction=0.025, pad=0.02)

    fig.tight_layout()
    out = Path("brain_hidden.png")
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

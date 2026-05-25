#!/usr/bin/env python3
"""Plot the unsupervised competition experiment.

Reads comp_spikes.csv, comp_weights.csv, comp_response.csv from cwd and writes
brain_competition.png with three panels:
  1. Spike raster of the LAST few episodes, colored by pattern, showing each
     readout firing for a distinct pattern.
  2. Final input→readout weight matrix as a heatmap (which inputs each readout
     learned to listen to).
  3. Test-phase response matrix (readout × pattern), showing specialization.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


EPISODE_MS = 60.0
N_INPUTS = 8
N_READS = 4
LAST_N_EPISODES = 16


def load_spikes(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(
                (int(row["episode"]), int(row["pattern"]), float(row["t"]), int(row["neuron"]))
            )
    return rows


def load_weights(path):
    final = {}  # (pre, post) -> w_final
    with open(path) as f:
        for row in csv.DictReader(f):
            ep = int(row["episode"])
            key = (int(row["pre"]), int(row["post"]))
            final[(ep, key)] = float(row["w"])
    last_ep = max(ep for ep, _ in final.keys())
    return {key: w for (ep, key), w in final.items() if ep == last_ep}


def load_response(path):
    mat = np.zeros((N_READS, 4))
    with open(path) as f:
        for row in csv.DictReader(f):
            mat[int(row["readout"]), int(row["pattern"])] = float(row["avg_count"])
    return mat


def main():
    paths = [Path("comp_spikes.csv"), Path("comp_weights.csv"), Path("comp_response.csv")]
    for p in paths:
        if not p.exists():
            print(f"missing {p}; run the experiment from this directory", file=sys.stderr)
            sys.exit(1)

    spikes = load_spikes(paths[0])
    final_w = load_weights(paths[1])
    response = load_response(paths[2])

    max_ep = max(ep for ep, _, _, _ in spikes)
    ep_floor = max_ep - LAST_N_EPISODES + 1

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], width_ratios=[1, 1])
    ax_raster = fig.add_subplot(gs[0, :])
    ax_weights = fig.add_subplot(gs[1, 0])
    ax_response = fig.add_subplot(gs[1, 1])

    # --- Raster of last LAST_N_EPISODES, colored by pattern ---
    pattern_colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    by_pat = defaultdict(list)
    for ep, pat, t, n in spikes:
        if ep >= ep_floor:
            by_pat[pat].append((ep - ep_floor) * EPISODE_MS + t)
            by_pat[pat + 100].append(n)  # parallel list of neurons keyed under +100

    for pat in range(4):
        xs = by_pat.get(pat, [])
        ys = by_pat.get(pat + 100, [])
        ax_raster.scatter(xs, ys, s=16, marker="|", c=pattern_colors[pat], label=f"P{pat}")
    # Episode boundaries
    for k in range(1, LAST_N_EPISODES):
        ax_raster.axvline(k * EPISODE_MS, color="lightgray", lw=0.5)
    ax_raster.set_xlabel("time (ms, concatenated across last 16 episodes)")
    ax_raster.set_ylabel("neuron")
    ax_raster.set_yticks(list(range(N_INPUTS + N_READS)))
    ax_raster.axhline(N_INPUTS - 0.5, color="black", lw=0.8, linestyle=":")
    ax_raster.text(-3, N_INPUTS - 0.5, "←inputs / readouts→", rotation=90,
                   va="center", ha="right", fontsize=8, color="gray")
    ax_raster.set_title(f"Spike raster, last {LAST_N_EPISODES} episodes (colored by pattern)")
    ax_raster.legend(loc="upper right", fontsize=8, ncol=4)

    # --- Final weight matrix: readouts (rows) × inputs (cols) ---
    W = np.zeros((N_READS, N_INPUTS))
    for (pre, post), w in final_w.items():
        if pre < N_INPUTS and post >= N_INPUTS:
            W[post - N_INPUTS, pre] = w
    im1 = ax_weights.imshow(W, cmap="viridis", aspect="auto", vmin=0)
    ax_weights.set_xticks(range(N_INPUTS))
    ax_weights.set_yticks(range(N_READS))
    ax_weights.set_yticklabels([f"R{r}" for r in range(N_READS)])
    ax_weights.set_xlabel("input neuron")
    ax_weights.set_title("Final input→readout weights")
    fig.colorbar(im1, ax=ax_weights, fraction=0.046, pad=0.04)
    # Annotate each cell
    for r in range(N_READS):
        for i in range(N_INPUTS):
            ax_weights.text(i, r, f"{W[r,i]:.2f}", ha="center", va="center",
                            color="white" if W[r, i] < W.max() * 0.5 else "black", fontsize=7)

    # --- Response matrix: readouts × patterns ---
    im2 = ax_response.imshow(response, cmap="magma", aspect="auto", vmin=0)
    ax_response.set_xticks(range(4))
    ax_response.set_xticklabels([f"P{p}" for p in range(4)])
    ax_response.set_yticks(range(N_READS))
    ax_response.set_yticklabels([f"R{r}" for r in range(N_READS)])
    ax_response.set_xlabel("pattern")
    ax_response.set_title("Test-phase response (spikes per presentation)")
    fig.colorbar(im2, ax=ax_response, fraction=0.046, pad=0.04)
    for r in range(N_READS):
        for p in range(4):
            ax_response.text(p, r, f"{response[r,p]:.1f}", ha="center", va="center",
                             color="white" if response[r, p] < response.max() * 0.5 else "black",
                             fontsize=10, fontweight="bold")

    fig.tight_layout()
    out = Path("brain_competition.png")
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

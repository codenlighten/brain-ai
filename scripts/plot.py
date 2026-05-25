#!/usr/bin/env python3
"""Plot SNN spike raster and weight evolution from the experiment CSVs.

Reads spikes.csv and weights.csv from the current directory (typically
build/ after running the experiment) and writes brain_viz.png alongside.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


EPISODE_MS = 60.0  # must match the run() total_time in the experiment


def load_spikes(path):
    eps, ts, ns = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            eps.append(int(row["episode"]))
            ts.append(float(row["t"]))
            ns.append(int(row["neuron"]))
    return eps, ts, ns


def load_weights(path):
    by_syn = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (int(row["syn"]), int(row["pre"]), int(row["post"]))
            by_syn[key].append((int(row["episode"]), float(row["w"])))
    for k in by_syn:
        by_syn[k].sort()
    return by_syn


def main():
    spikes_path = Path("spikes.csv")
    weights_path = Path("weights.csv")
    if not spikes_path.exists() or not weights_path.exists():
        print(
            f"missing {spikes_path} or {weights_path}; "
            "run the experiment from this directory first",
            file=sys.stderr,
        )
        sys.exit(1)

    eps, ts, ns = load_spikes(spikes_path)
    by_syn = load_weights(weights_path)

    fig, (ax_raster, ax_weights) = plt.subplots(2, 1, figsize=(11, 8))

    # --- Raster: episodes concatenated along x-axis, color by pattern parity ---
    a_x, a_y, b_x, b_y = [], [], [], []
    for ep, t, n in zip(eps, ts, ns):
        x = ep * EPISODE_MS + t
        if ep % 2 == 0:
            a_x.append(x)
            a_y.append(n)
        else:
            b_x.append(x)
            b_y.append(n)
    ax_raster.scatter(a_x, a_y, s=12, marker="|", c="tab:blue", label="pattern A episodes")
    ax_raster.scatter(b_x, b_y, s=12, marker="|", c="tab:orange", label="pattern B episodes")
    ax_raster.set_xlabel("global time (ms, episodes concatenated)")
    ax_raster.set_ylabel("neuron index")
    ax_raster.set_yticks(sorted(set(ns)))
    ax_raster.set_title("Spike raster — neurons 0,1 = inputs; 2,3 = readouts (R0, R1)")
    ax_raster.legend(loc="upper right", fontsize=8)
    ax_raster.grid(True, axis="y", alpha=0.2)

    # --- Weights: one line per synapse over episodes ---
    correct = {(0, 2), (1, 3)}  # input → matched readout
    for (_syn, pre, post), pts in sorted(by_syn.items()):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        is_correct = (pre, post) in correct
        ax_weights.plot(
            xs,
            ys,
            label=f"{pre}→{post}" + ("  (correct)" if is_correct else ""),
            linewidth=2 if is_correct else 1,
            linestyle="-" if is_correct else "--",
        )
    ax_weights.set_xlabel("episode")
    ax_weights.set_ylabel("synaptic weight")
    ax_weights.set_title("Synaptic weight evolution during training")
    ax_weights.legend(loc="center right", fontsize=9)
    ax_weights.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path("brain_viz.png")
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
